import logging

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from dynagluon.db import (
    DatabaseStore,
    DeploymentSpec,
    PredictionBatch,
    SQLAlchemyLogHandler,
    compute_feature_hash,
    generate_predictions_table_name,
    resolve_database_url,
)


def test_compute_feature_hash_deterministic():
    cols = ['b', 'a', 'c']
    row1 = {'a': 1.5, 'b': 'cat', 'c': np.nan}
    row2 = {'c': None, 'a': np.float64(1.5), 'b': 'cat'}

    h1 = compute_feature_hash(row1, cols)
    h2 = compute_feature_hash(row2, ['a', 'b', 'c'])

    assert len(h1) == 64
    assert h1 == h2


def test_database_store_deployment_run_and_predictions(tmp_path):
    db_url = f'sqlite:///{tmp_path / "deploy.db"}'
    store = DatabaseStore(db_url)
    store.init_schema()

    spec = DeploymentSpec(
        model_path='AutogluonModels/demo',
        model_name='WeightedEnsemble_L2',
        target_column='target',
        problem_type='binary',
        feature_columns=('f1', 'f2'),
        predictions_table='predictions',
        name='demo_v1',
        config={'model': 'best'},
        run_summary={'best_model': 'WeightedEnsemble_L2'},
    )
    dep_id = store.register_deployment(spec)
    assert dep_id

    # Reusing the same deployment_id succeeds
    reused_spec = DeploymentSpec(
        model_path=spec.model_path,
        model_name=spec.model_name,
        target_column=spec.target_column,
        problem_type=spec.problem_type,
        feature_columns=spec.feature_columns,
        deployment_id=dep_id,
    )
    assert store.register_deployment(reused_spec) == dep_id

    run_id = store.start_run(dep_id, input_source='test.csv')
    feature_df = pd.DataFrame({'f1': [1.0, 2.5, 3.0], 'f2': [10, 20, 30]})
    preds = pd.Series([0, 1, 1], name='predicted_target')
    probas = pd.DataFrame({0: [0.8, 0.2, 0.1], 1: [0.2, 0.8, 0.9]})

    inserted = store.write_predictions(
        PredictionBatch(
            table_name='predictions',
            deployment_id=dep_id,
            run_id=run_id,
            feature_df=feature_df,
            feature_columns=('f1', 'f2'),
            predictions=preds,
            prediction_col='predicted_target',
            probabilities=probas,
        )
    )
    assert inserted == 3

    store.finish_run(
        run_id,
        row_count=inserted,
        duration_seconds=0.123,
        status='succeeded',
    )

    # Create a separate ground_truth table and verify exact feature match JOIN
    gt_df = pd.DataFrame(
        {'f1': [1.0, 2.5, 3.0], 'f2': [10, 20, 30], 'target': [0, 1, 0]}
    )
    gt_df.to_sql('ground_truth', store.engine, index=False)

    with store.engine.connect() as conn:
        joined = conn.execute(
            text(
                'SELECT p.predicted_target, gt.target '
                'FROM predictions p '
                'JOIN ground_truth gt '
                '  ON p.f1 IS gt.f1 AND p.f2 IS gt.f2 '
                'WHERE p.deployment_id = :dep_id '
                'ORDER BY p.f1'
            ),
            {'dep_id': dep_id},
        ).fetchall()

    assert joined == [(0, 0), (1, 1), (1, 0)]
    store.close()


def test_predictions_table_schema_mismatch_raises(tmp_path):
    db_url = f'sqlite:///{tmp_path / "mismatch.db"}'
    store = DatabaseStore(db_url)
    store.init_schema()

    df1 = pd.DataFrame({'f1': [1.0], 'f2': [2.0]})
    store.ensure_predictions_table(
        'predictions', df1, ('f1', 'f2'), 'predicted_y', pd.Series([1]).dtype
    )

    df2 = pd.DataFrame({'f1': [1.0], 'f3': [3.0]})
    with pytest.raises(ValueError, match='missing required columns'):
        store.ensure_predictions_table(
            'predictions',
            df2,
            ('f1', 'f3'),
            'predicted_y',
            pd.Series([1]).dtype,
        )
    store.close()


def test_predictions_table_reserved_column_collision_raises(tmp_path):
    db_url = f'sqlite:///{tmp_path / "collision.db"}'
    store = DatabaseStore(db_url)
    store.init_schema()

    df = pd.DataFrame({'feature_hash': ['abc']})
    with pytest.raises(ValueError, match='reserved tracking columns'):
        store.ensure_predictions_table(
            'predictions',
            df,
            ('feature_hash',),
            'predicted_y',
            pd.Series([1]).dtype,
        )
    store.close()


def test_register_unknown_deployment_id_raises(tmp_path):
    db_url = f'sqlite:///{tmp_path / "unknown.db"}'
    store = DatabaseStore(db_url)
    store.init_schema()

    spec = DeploymentSpec(
        model_path='AutogluonModels/demo',
        model_name='GBM',
        target_column='target',
        problem_type='binary',
        feature_columns=('f1',),
        deployment_id='does-not-exist',
    )
    with pytest.raises(ValueError, match='was not found'):
        store.register_deployment(spec)
    store.close()


def test_sqlalchemy_log_handler_captures_and_skips_sqlalchemy(tmp_path):
    db_url = f'sqlite:///{tmp_path / "logs.db"}'
    store = DatabaseStore(db_url)
    store.init_schema()

    spec = DeploymentSpec(
        model_path='AutogluonModels/demo',
        model_name='GBM',
        target_column='target',
        problem_type='binary',
        feature_columns=('f1',),
    )
    dep_id = store.register_deployment(spec)
    run_id = store.start_run(dep_id, input_source='data.csv')

    handler = SQLAlchemyLogHandler(
        store, deployment_id=dep_id, run_id=run_id, batch_size=5
    )
    test_logger = logging.getLogger('dynagluon.test_logger')
    sa_logger = logging.getLogger('sqlalchemy.engine')
    test_logger.setLevel(logging.INFO)
    sa_logger.setLevel(logging.INFO)
    test_logger.addHandler(handler)
    sa_logger.addHandler(handler)

    try:
        test_logger.info('Starting inference batch')
        sa_logger.info('SELECT 1')
        test_logger.error('Sample error')
    finally:
        test_logger.removeHandler(handler)
        sa_logger.removeHandler(handler)
        handler.close()

    with store.engine.connect() as conn:
        rows = conn.execute(
            text(
                'SELECT level, logger_name, message '
                'FROM model_logs '
                'WHERE deployment_id = :dep_id AND run_id = :run_id '
                'ORDER BY id'
            ),
            {'dep_id': dep_id, 'run_id': run_id},
        ).fetchall()

    assert rows == [
        ('INFO', 'dynagluon.test_logger', 'Starting inference batch'),
        ('ERROR', 'dynagluon.test_logger', 'Sample error'),
    ]
    store.close()


def test_resolve_database_url(tmp_path):
    # Plain name without extension appends .db
    db_name = str(tmp_path / 'iris_monitoring')
    url = resolve_database_url(db_name)
    assert url == f'sqlite:///{(tmp_path / "iris_monitoring.db").as_posix()}'

    # Path with extension preserves suffix and creates parent directories
    nested = tmp_path / 'nested' / 'preds.sqlite'
    nested_url = resolve_database_url(str(nested))
    assert nested_url == f'sqlite:///{nested.as_posix()}'
    assert nested.parent.is_dir()

    # Full SQLAlchemy URL is returned unchanged
    pg_url = 'postgresql+psycopg://user:pass@localhost/dynagluon'
    assert resolve_database_url(pg_url) == pg_url

    with pytest.raises(ValueError, match='non-empty'):
        resolve_database_url('   ')


def test_generate_predictions_table_name_unique_and_safe():
    t1 = generate_predictions_table_name('iris-preds')
    t2 = generate_predictions_table_name('iris-preds')
    assert t1.startswith('iris_preds_')
    assert t2.startswith('iris_preds_')
    assert t1 != t2

    t_num = generate_predictions_table_name('123batch')
    assert t_num.startswith('t_123batch_')


def test_engine_predict_creates_new_table_per_run(tmp_path, monkeypatch):
    import sys
    import types

    # Provide a minimal stub for autogluon.tabular if not installed in test env
    if 'autogluon.tabular' not in sys.modules:
        ag_mod = types.ModuleType('autogluon')
        ag_tab = types.ModuleType('autogluon.tabular')

        class _StubTabularPredictor:
            pass

        ag_tab.TabularPredictor = _StubTabularPredictor
        monkeypatch.setitem(sys.modules, 'autogluon', ag_mod)
        monkeypatch.setitem(sys.modules, 'autogluon.tabular', ag_tab)

    from sqlalchemy import create_engine, inspect

    from dynagluon.cli import build_parser
    from dynagluon.engine import TabDynaGluonEngine

    class _FakeFeatureMeta:
        def get_features(self):
            return ['sepal_length', 'sepal_width']

    class _FakePredictor:
        label = 'species'
        problem_type = 'multiclass'
        model_best = 'LightGBM'
        feature_metadata_in = _FakeFeatureMeta()

        def predict(self, df, model=None):
            return pd.Series(['setosa'] * len(df), index=df.index)

        def predict_proba(self, df, model=None):
            return pd.DataFrame(
                {'setosa': [0.95] * len(df), 'versicolor': [0.05] * len(df)},
                index=df.index,
            )

    # Verify CLI parser accepts --database / --db, --table-prefix, --no-output
    parser = build_parser()
    parsed = parser.parse_args(
        [
            'predict',
            '--model-path',
            str(tmp_path),
            '--data',
            str(tmp_path / 'in.csv'),
            '--db',
            str(tmp_path / 'iris_mon'),
            '--table-prefix',
            'iris_run',
            '--no-output',
        ]
    )
    assert parsed.database == str(tmp_path / 'iris_mon')
    assert parsed.table_prefix == 'iris_run'
    assert parsed.no_output is True

    # Prepare input CSV (with actual target column present)
    input_csv = tmp_path / 'iris_sample.csv'
    pd.DataFrame(
        {
            'sepal_length': [5.1, 4.9],
            'sepal_width': [3.5, 3.0],
            'species': ['setosa', 'versicolor'],
        }
    ).to_csv(input_csv, index=False)

    db_name = str(tmp_path / 'iris_monitoring')
    engine = TabDynaGluonEngine(config_dict={'save_path': str(tmp_path)})
    engine.predictor = _FakePredictor()

    # First prediction run
    out1 = tmp_path / 'preds1.csv'
    res1 = engine.predict(
        str(input_csv),
        output_path=str(out1),
        database=db_name,
        predictions_table_prefix='iris_preds',
    )
    table1 = engine.last_predictions_table
    assert table1 is not None
    assert table1.startswith('iris_preds_')
    assert 'predicted_species' in res1.columns

    # Second prediction run against the same database creates a second table
    # and skips writing a CSV file when output_path=None
    out2 = tmp_path / 'preds2.csv'
    engine.predict(
        str(input_csv),
        output_path=None,
        database=db_name,
        predictions_table_prefix='iris_preds',
    )
    assert not out2.exists()
    table2 = engine.last_predictions_table
    assert table2 is not None
    assert table2 != table1

    # Inspect the SQLite database directly
    sa_engine = create_engine(f'sqlite:///{(tmp_path / "iris_monitoring.db").as_posix()}')
    try:
        tables = set(inspect(sa_engine).get_table_names())
        assert {'deployments', 'prediction_runs', 'model_logs', table1, table2}.issubset(
            tables
        )

        with sa_engine.connect() as conn:
            run_tables = [
                r[0]
                for r in conn.execute(
                    text(
                        'SELECT predictions_table FROM prediction_runs '
                        'WHERE status = "succeeded" ORDER BY started_at'
                    )
                ).fetchall()
            ]
            assert set(run_tables) == {table1, table2}

            rows_t1 = conn.execute(
                text(
                    f'SELECT sepal_length, sepal_width, actual_species, '
                    f'predicted_species '
                    f'FROM {table1} ORDER BY sepal_length'
                )
            ).fetchall()
            assert rows_t1 == [
                (4.9, 3.0, 'versicolor', 'setosa'),
                (5.1, 3.5, 'setosa', 'setosa'),
            ]
    finally:
        sa_engine.dispose()
