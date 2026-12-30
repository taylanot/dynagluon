"""Database persistence layer and logging handler for DynaGluon deployments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime  # ty: ignore[missing-module-member]
import hashlib
import json
import logging
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING
import uuid

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    inspect,
    select,
    text,
    update,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.engine import Engine
    from sqlalchemy.sql.type_api import TypeEngine

logger = logging.getLogger(__name__)

RESERVED_PREDICTION_COLUMNS: frozenset[str] = frozenset(
    {
        'prediction_id',
        'deployment_id',
        'run_id',
        'feature_hash',
        'prediction_proba_json',
        'predicted_at',
    }
)

METADATA = MetaData()

deployments_table = Table(
    'deployments',
    METADATA,
    Column('deployment_id', String(36), primary_key=True),
    Column('name', String(255), nullable=True),
    Column('model_path', Text, nullable=False),
    Column('model_name', String(255), nullable=False),
    Column('target_column', String(255), nullable=False),
    Column('problem_type', String(64), nullable=False),
    Column('feature_columns_json', Text, nullable=False),
    Column('predictions_table', String(255), nullable=False),
    Column('config_json', Text, nullable=True),
    Column('run_summary_json', Text, nullable=True),
    Column('status', String(32), nullable=False),
    Column('created_at', DateTime(timezone=True), nullable=False),
    Column('updated_at', DateTime(timezone=True), nullable=False),
)

prediction_runs_table = Table(
    'prediction_runs',
    METADATA,
    Column('run_id', String(36), primary_key=True),
    Column(
        'deployment_id',
        String(36),
        ForeignKey('deployments.deployment_id'),
        nullable=False,
        index=True,
    ),
    Column('input_source', Text, nullable=False),
    Column('predictions_table', String(255), nullable=True),
    Column('row_count', Integer, nullable=False, default=0),
    Column('duration_seconds', Float, nullable=True),
    Column('status', String(32), nullable=False),
    Column('error_message', Text, nullable=True),
    Column('started_at', DateTime(timezone=True), nullable=False),
    Column('finished_at', DateTime(timezone=True), nullable=True),
)

model_logs_table = Table(
    'model_logs',
    METADATA,
    Column('id', Integer, primary_key=True, autoincrement=True),
    Column(
        'deployment_id',
        String(36),
        ForeignKey('deployments.deployment_id'),
        nullable=True,
        index=True,
    ),
    Column(
        'run_id',
        String(36),
        ForeignKey('prediction_runs.run_id'),
        nullable=True,
        index=True,
    ),
    Column('timestamp', DateTime(timezone=True), nullable=False, index=True),
    Column('level', String(16), nullable=False),
    Column('logger_name', String(255), nullable=False),
    Column('message', Text, nullable=False),
    Column('exception', Text, nullable=True),
)


@dataclass(frozen=True)
class DeploymentSpec:
    """Metadata describing a deployed model registration."""

    model_path: str
    model_name: str
    target_column: str
    problem_type: str
    feature_columns: tuple[str, ...]
    predictions_table: str = 'predictions'
    deployment_id: str | None = None
    name: str | None = None
    config: Mapping[str, object] | None = None
    run_summary: Mapping[str, object] | None = None


@dataclass(frozen=True)
class PredictionBatch:
    """Batch of predictions and exact input features to persist."""

    table_name: str
    deployment_id: str
    run_id: str
    feature_df: pd.DataFrame
    feature_columns: tuple[str, ...]
    predictions: pd.Series
    prediction_col: str
    probabilities: pd.DataFrame | None = None
    actual_values: pd.Series | None = None
    actual_col: str | None = None


def resolve_database_url(database: str) -> str:
    """
    Resolve a database name, file path, or SQLAlchemy URL into a SQLAlchemy URL.

    Plain names without a scheme (e.g. ``iris_monitoring`` or ``monitoring.db``)
    are converted to local SQLite URLs (appending ``.db`` when no suffix is
    present) and their parent directories are created automatically.

    Parameters
    ----------
    database : str
        Database name, SQLite file path, or full SQLAlchemy URL.

    Returns
    -------
    str
        SQLAlchemy-compatible database URL.
    """
    raw = database.strip()
    if not raw:
        raise ValueError('database must be a non-empty string.')

    if '://' in raw:
        return raw

    db_path = Path(raw)
    if not db_path.suffix:
        db_path = db_path.with_suffix('.db')
    if db_path.parent and str(db_path.parent) != '.':
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return f'sqlite:///{db_path.as_posix()}'


def generate_predictions_table_name(
    prefix: str = 'predictions',
    *,
    timestamp: datetime | None = None,
    suffix: str | None = None,
) -> str:
    """
    Generate a unique SQL-safe table name for a single prediction run.

    Parameters
    ----------
    prefix : str, default 'predictions'
        Base prefix for the table name.
    timestamp : datetime, optional
        UTC timestamp to embed in the table name. Defaults to now (UTC).
    suffix : str, optional
        Short unique identifier suffix. Defaults to an 8-char random hex token.

    Returns
    -------
    str
        SQL-safe unique table name (e.g. ``predictions_20261223_105500_a1b2c3d4``).
    """
    cleaned = re.sub(r'[^0-9a-zA-Z_]+', '_', prefix.strip()).strip('_')
    if not cleaned:
        cleaned = 'predictions'
    if cleaned[0].isdigit():
        cleaned = f't_{cleaned}'

    ts = (timestamp or datetime.now(UTC)).strftime('%Y%m%d_%H%M%S')
    token = (suffix or uuid.uuid4().hex[:8]).lower()
    token = re.sub(r'[^0-9a-zA-Z_]+', '', token) or uuid.uuid4().hex[:8]
    return f'{cleaned}_{ts}_{token}'


def _normalize_scalar(value: object) -> object:
    """Convert pandas/numpy scalars and missing values to Python primitives."""
    if (
        value is None
        or (isinstance(value, float) and math.isnan(value))
        or pd.isna(value)
    ):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, 'item') and callable(value.item):
        return value.item()
    return value


def _normalize_for_hash(value: object) -> object:
    """Normalize a feature value into a JSON-serializable canonical form."""
    normalized = _normalize_scalar(value)
    if isinstance(normalized, datetime):
        return normalized.isoformat()
    return normalized


def compute_feature_hash(
    row_values: Mapping[str, object],
    feature_columns: Sequence[str],
) -> str:
    """
    Compute a deterministic SHA-256 hash over canonicalized feature values.

    Parameters
    ----------
    row_values : Mapping of str to object
        Feature name to value mapping for a single row.
    feature_columns : Sequence of str
        Ordered or unordered feature names to include in the hash.

    Returns
    -------
    str
        Hex-encoded SHA-256 digest of the canonical JSON feature payload.
    """
    canonical = {
        col: _normalize_for_hash(row_values.get(col))
        for col in sorted(feature_columns)
    }
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(',', ':'),
        default=str,
    ).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _infer_sqlalchemy_type(dtype: object) -> TypeEngine[object]:
    """Map a pandas dtype to an appropriate SQLAlchemy column type."""
    if pd.api.types.is_bool_dtype(dtype):
        return Boolean()
    if pd.api.types.is_integer_dtype(dtype):
        return BigInteger()
    if pd.api.types.is_float_dtype(dtype):
        return Float()
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return DateTime(timezone=True)
    return Text()


class DatabaseStore:
    """SQLAlchemy-backed store for deployments, runs, logs, and predictions."""

    def __init__(self, database_url: str) -> None:
        """
        Initialize the database store.

        Parameters
        ----------
        database_url : str
            SQLAlchemy connection URL (e.g. ``sqlite:///deploy.db`` or
            ``postgresql+psycopg://user:pass@host/db``).
        """
        if not database_url or not database_url.strip():
            raise ValueError('database_url must be a non-empty string.')
        self.database_url = database_url
        self.engine: Engine = create_engine(database_url, future=True)

    def init_schema(self) -> None:
        """Create static deployment tracking tables and add missing columns."""
        METADATA.create_all(self.engine)
        inspector = inspect(self.engine)
        if inspector.has_table('prediction_runs'):
            existing = {
                col['name'] for col in inspector.get_columns('prediction_runs')
            }
            migrations = {
                'predictions_table': 'VARCHAR(255)',
            }
            missing = [
                (name, col_type)
                for name, col_type in migrations.items()
                if name not in existing
            ]
            if missing:
                with self.engine.begin() as conn:
                    for col_name, col_type in missing:
                        conn.execute(
                            text(
                                f'ALTER TABLE prediction_runs '
                                f'ADD COLUMN {col_name} {col_type}'
                            )
                        )

    def register_deployment(self, spec: DeploymentSpec) -> str:
        """
        Register a new deployment or validate and reuse an existing one.

        Parameters
        ----------
        spec : DeploymentSpec
            Deployment metadata specification.

        Returns
        -------
        str
            The active ``deployment_id``.
        """
        now = datetime.now(UTC)
        if spec.deployment_id:
            with self.engine.begin() as conn:
                existing = conn.execute(
                    select(deployments_table.c.deployment_id).where(
                        deployments_table.c.deployment_id
                        == spec.deployment_id,
                    )
                ).first()
                if existing is None:
                    raise ValueError(
                        f"Deployment ID '{spec.deployment_id}' was not found."
                    )
                conn.execute(
                    update(deployments_table)
                    .where(
                        deployments_table.c.deployment_id
                        == spec.deployment_id,
                    )
                    .values(updated_at=now, status='active')
                )
            return spec.deployment_id

        deployment_id = str(uuid.uuid4())
        row = {
            'deployment_id': deployment_id,
            'name': spec.name,
            'model_path': spec.model_path,
            'model_name': spec.model_name,
            'target_column': spec.target_column,
            'problem_type': spec.problem_type,
            'feature_columns_json': json.dumps(list(spec.feature_columns)),
            'predictions_table': spec.predictions_table,
            'config_json': (
                json.dumps(dict(spec.config), default=str)
                if spec.config is not None
                else None
            ),
            'run_summary_json': (
                json.dumps(dict(spec.run_summary), default=str)
                if spec.run_summary is not None
                else None
            ),
            'status': 'active',
            'created_at': now,
            'updated_at': now,
        }
        with self.engine.begin() as conn:
            conn.execute(deployments_table.insert().values(**row))
        return deployment_id

    def start_run(
        self,
        deployment_id: str,
        input_source: str,
        predictions_table: str | None = None,
    ) -> str:
        """Create a new prediction run record with status ``running``."""
        run_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        with self.engine.begin() as conn:
            conn.execute(
                prediction_runs_table.insert().values(
                    run_id=run_id,
                    deployment_id=deployment_id,
                    input_source=input_source,
                    predictions_table=predictions_table,
                    row_count=0,
                    duration_seconds=None,
                    status='running',
                    error_message=None,
                    started_at=now,
                    finished_at=None,
                )
            )
        return run_id

    def finish_run(
        self,
        run_id: str,
        *,
        row_count: int,
        duration_seconds: float,
        status: str,
        error_message: str | None = None,
    ) -> None:
        """Update a prediction run record upon completion or failure."""
        with self.engine.begin() as conn:
            conn.execute(
                update(prediction_runs_table)
                .where(prediction_runs_table.c.run_id == run_id)
                .values(
                    row_count=row_count,
                    duration_seconds=round(duration_seconds, 4),
                    status=status,
                    error_message=error_message,
                    finished_at=datetime.now(UTC),
                )
            )

    def ensure_predictions_table(
        self,
        table_name: str,
        feature_df: pd.DataFrame,
        feature_columns: Sequence[str],
        prediction_col: str,
        prediction_dtype: object,
        *,
        actual_col: str | None = None,
        actual_dtype: object = None,
    ) -> Table:
        """
        Create or validate a predictions table with exact feature columns.

        Parameters
        ----------
        table_name : str
            Target SQL table name.
        feature_df : pd.DataFrame
            DataFrame containing the exact model input features.
        feature_columns : Sequence of str
            Exact feature column names used by the model.
        prediction_col : str
            Name of the predicted label column (e.g. ``predicted_target``).
        prediction_dtype : object
            Pandas dtype of the predictions Series.
        actual_col : str, optional
            Name of the actual ground-truth label column (e.g. ``actual_target``)
            when labels are present in the input data.
        actual_dtype : object, optional
            Pandas dtype of the actual label Series.

        Returns
        -------
        sqlalchemy.Table
            SQLAlchemy Table object ready for insertion.
        """
        user_cols = {*feature_columns, prediction_col}
        if actual_col:
            user_cols.add(actual_col)
        collisions = RESERVED_PREDICTION_COLUMNS.intersection(user_cols)
        if collisions:
            raise ValueError(
                'Feature or prediction column names collide with reserved '
                f'tracking columns: {sorted(collisions)}'
            )

        inspector = inspect(self.engine)
        if inspector.has_table(table_name):
            existing_cols = {
                col['name'] for col in inspector.get_columns(table_name)
            }
            required_cols = {
                *RESERVED_PREDICTION_COLUMNS,
                *feature_columns,
                prediction_col,
            }
            if actual_col:
                required_cols.add(actual_col)
            missing = required_cols - existing_cols
            if missing:
                raise ValueError(
                    f"Existing predictions table '{table_name}' is missing "
                    f'required columns {sorted(missing)}. Use a distinct '
                    "'predictions_table' name for models with different "
                    'feature schemas.'
                )
            dyn_meta = MetaData()
            return Table(table_name, dyn_meta, autoload_with=self.engine)

        dyn_meta = MetaData()
        columns: list[Column[object]] = [
            Column('prediction_id', String(36), primary_key=True),
            Column('deployment_id', String(36), nullable=False),
            Column('run_id', String(36), nullable=False),
            Column('feature_hash', String(64), nullable=False),
        ]
        for col_name in feature_columns:
            col_type = _infer_sqlalchemy_type(feature_df[col_name].dtype)
            columns.append(Column(col_name, col_type, nullable=True))

        if actual_col:
            columns.append(
                Column(
                    actual_col,
                    _infer_sqlalchemy_type(actual_dtype),
                    nullable=True,
                )
            )

        columns.extend(
            [
                Column(
                    prediction_col,
                    _infer_sqlalchemy_type(prediction_dtype),
                    nullable=True,
                ),
                Column('prediction_proba_json', Text, nullable=True),
                Column(
                    'predicted_at', DateTime(timezone=True), nullable=False
                ),
            ]
        )

        pred_table = Table(table_name, dyn_meta, *columns)
        Index(f'ix_{table_name}_deployment_id', pred_table.c.deployment_id)
        Index(f'ix_{table_name}_run_id', pred_table.c.run_id)
        Index(f'ix_{table_name}_feature_hash', pred_table.c.feature_hash)
        Index(f'ix_{table_name}_predicted_at', pred_table.c.predicted_at)
        dyn_meta.create_all(self.engine)
        return pred_table

    def write_predictions(self, batch: PredictionBatch) -> int:
        """
        Persist predictions alongside exact input features and feature hashes.

        Parameters
        ----------
        batch : PredictionBatch
            Batch of features, predictions, and optional probabilities.

        Returns
        -------
        int
            Number of prediction rows inserted.
        """
        pred_table = self.ensure_predictions_table(
            table_name=batch.table_name,
            feature_df=batch.feature_df,
            feature_columns=batch.feature_columns,
            prediction_col=batch.prediction_col,
            prediction_dtype=batch.predictions.dtype,
            actual_col=(
                batch.actual_col
                if batch.actual_col and batch.actual_values is not None
                else None
            ),
            actual_dtype=(
                batch.actual_values.dtype
                if batch.actual_values is not None
                else None
            ),
        )

        now = datetime.now(UTC)
        feature_records = batch.feature_df[
            list(batch.feature_columns)
        ].to_dict(orient='records')
        pred_values = list(batch.predictions)
        actual_values = (
            list(batch.actual_values)
            if batch.actual_col and batch.actual_values is not None
            else None
        )
        proba_records = (
            batch.probabilities.to_dict(orient='records')
            if batch.probabilities is not None
            else None
        )

        rows: list[dict[str, object]] = []
        for idx, raw_features in enumerate(feature_records):
            str_features = {str(k): v for k, v in raw_features.items()}
            row_dict: dict[str, object] = {
                'prediction_id': str(uuid.uuid4()),
                'deployment_id': batch.deployment_id,
                'run_id': batch.run_id,
                'feature_hash': compute_feature_hash(
                    str_features, batch.feature_columns
                ),
                batch.prediction_col: _normalize_scalar(pred_values[idx]),
                'prediction_proba_json': (
                    json.dumps(
                        {
                            str(k): _normalize_for_hash(v)
                            for k, v in proba_records[idx].items()
                        },
                        sort_keys=True,
                    )
                    if proba_records is not None
                    else None
                ),
                'predicted_at': now,
            }
            if batch.actual_col and actual_values is not None:
                row_dict[batch.actual_col] = _normalize_scalar(
                    actual_values[idx]
                )
            for col in batch.feature_columns:
                row_dict[col] = _normalize_scalar(str_features.get(col))
            rows.append(row_dict)

        if not rows:
            return 0

        with self.engine.begin() as conn:
            conn.execute(pred_table.insert(), rows)
        return len(rows)

    def write_log_records(self, records: Sequence[dict[str, object]]) -> None:
        """Bulk-insert structured log records into ``model_logs``."""
        if not records:
            return
        with self.engine.begin() as conn:
            conn.execute(model_logs_table.insert(), list(records))

    def close(self) -> None:
        """Dispose the underlying SQLAlchemy engine."""
        self.engine.dispose()


class SQLAlchemyLogHandler(logging.Handler):
    """Logging handler that persists Python log records to ``model_logs``."""

    def __init__(
        self,
        store: DatabaseStore,
        deployment_id: str | None = None,
        run_id: str | None = None,
        *,
        level: int = logging.INFO,
        batch_size: int = 20,
    ) -> None:
        super().__init__(level=level)
        self.store = store
        self.deployment_id = deployment_id
        self.run_id = run_id
        self.batch_size = max(1, batch_size)
        self._buffer: list[dict[str, object]] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Buffer a log record and flush when batch_size or ERROR is reached."""
        if record.name == 'sqlalchemy' or record.name.startswith(
            'sqlalchemy.'
        ):
            return
        try:
            formatter = self.formatter or logging.Formatter()
            exc_text = (
                formatter.formatException(record.exc_info)
                if record.exc_info
                else None
            )
            entry: dict[str, object] = {
                'deployment_id': self.deployment_id,
                'run_id': self.run_id,
                'timestamp': datetime.fromtimestamp(record.created, tz=UTC),
                'level': record.levelname,
                'logger_name': record.name,
                'message': record.getMessage(),
                'exception': exc_text,
            }
            self._buffer.append(entry)
            if (
                len(self._buffer) >= self.batch_size
                or record.levelno >= logging.ERROR
            ):
                self.flush()
        except Exception:  # noqa: BLE001
            self.handleError(record)

    def flush(self) -> None:
        """Flush buffered log records to the database."""
        self.acquire()
        try:
            if self._buffer:
                pending = self._buffer
                self._buffer = []
                self.store.write_log_records(pending)
        finally:
            self.release()

    def close(self) -> None:
        """Flush any remaining log records and close the handler."""
        try:
            self.flush()
        finally:
            super().close()
