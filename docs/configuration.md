# Configuration (TOML)

DynaGluon uses [Dynaconf](https://www.dynaconf.com/) to manage configurations across environments (`default`, `development`, `experiment`, `prod`, etc.) in either **TOML** or **YAML** format.

Select an environment using `--env` on the CLI (or by exporting `ENV_FOR_DYNACONF`):

```bash
dynagluon train --config config.toml --env development --data sample_data.csv
dynagluon extend --config config.toml --env experiment --model-path AutogluonModels/experiment/
dynagluon refit --config config.toml --env prod --model-path AutogluonModels/prod/
```

---

## Minimal Example

A basic `config.toml` with a `default` environment for training and inference:

```toml
[default]
log_to_file = true

[default.train]
target_column = "target"
save_path = "AutogluonModels/default/"

[default.train.autogluon_fit_kwargs]
time_limit = 60
presets = "medium_quality"

[default.predict]
model = "best"
```

---

## Multi-Environment Example

Define a shared `[default]` section and override only what changes per environment (`development`, `experiment`, `prod`). All keys under `autogluon_fit_kwargs` are passed directly to AutoGluon's `TabularPredictor.fit()`.

### Fast Local Development
```toml
[development.train]
target_column = "target"
save_path = "AutogluonModels/dev/"

[development.train.autogluon_fit_kwargs]
time_limit = 15
presets = "medium_quality"

[development.train.autogluon_fit_kwargs.hyperparameters.GBM]
num_boost_round = 20
learning_rate = 0.1
```

### Experimentation with Hyperparameter Tuning & Stacking
```toml
[experiment.train]
target_column = "target"
save_path = "AutogluonModels/experiment/"

[experiment.train.autogluon_fit_kwargs]
time_limit = 120
presets = "high_quality"
num_bag_folds = 5
num_stack_levels = 1

[experiment.train.autogluon_fit_kwargs.hyperparameters.GBM]
learning_rate = 0.05

[experiment.train.autogluon_fit_kwargs.hyperparameters.NN_TORCH]
num_epochs = 10

[experiment.train.autogluon_fit_kwargs.hyperparameter_tune_kwargs]
searcher = "random"
scheduler = "local"
num_trials = 10
```

### Extending an Existing Model
```toml
[experiment.extend]
save_path = "AutogluonModels/experiment/"
new_save_path = "AutogluonModels/experiment_extended/"

[experiment.extend.autogluon_fit_kwargs]
time_limit = 60

[experiment.extend.autogluon_fit_kwargs.hyperparameters.CAT]
iterations = 50
```

### Production Refit & Prediction
```toml
[prod.refit]
save_path = "AutogluonModels/prod/"
new_save_path = "AutogluonModels/prod_refit/"
model = "best"

[prod.predict]
model = "best"
```

---

## Complete Example (`config.toml`)

Putting all four environments (`default`, `development`, `experiment`, and `prod`) together in a single file:

```toml
# ==============================================================================
# DEFAULT (Base configuration inherited by all environments)
# ==============================================================================
[default]
log_to_file = true

[default.train]
target_column = "target"
save_path = "AutogluonModels/default/"

[default.train.autogluon_fit_kwargs]
time_limit = 60
presets = "medium_quality"

[default.refit]
save_path = "AutogluonModels/default/"
new_save_path = "AutogluonModels/default_refit/"
model = "best"

[default.predict]
model = "best"

# ==============================================================================
# DEVELOPMENT (Fast iteration, minimal compute, quick local testing & debugging)
# ==============================================================================
[development]
log_to_file = true

[development.train]
target_column = "target"
save_path = "AutogluonModels/dev/"

[development.train.autogluon_fit_kwargs]
time_limit = 15
presets = "medium_quality"

[development.train.autogluon_fit_kwargs.hyperparameters.GBM]
num_boost_round = 20
learning_rate = 0.1

[development.extend]
save_path = "AutogluonModels/dev/"
new_save_path = "AutogluonModels/dev_extended/"

[development.extend.autogluon_fit_kwargs]
time_limit = 15

[development.extend.autogluon_fit_kwargs.hyperparameters.GBM]
num_boost_round = 30
learning_rate = 0.05

[development.refit]
save_path = "AutogluonModels/dev/"
new_save_path = "AutogluonModels/dev_refit/"
model = "best"

# ==============================================================================
# EXPERIMENT (Deep exploration: hyperparameter tuning, neural nets, stacking)
# ==============================================================================
[experiment]
log_to_file = true

[experiment.train]
target_column = "target"
save_path = "AutogluonModels/experiment/"

[experiment.train.autogluon_fit_kwargs]
time_limit = 120
presets = "high_quality"
num_bag_folds = 5
num_bag_sets = 1
num_stack_levels = 1

[experiment.train.autogluon_fit_kwargs.hyperparameters.GBM]
learning_rate = 0.05

[experiment.train.autogluon_fit_kwargs.hyperparameters.RF]
criterion = "gini"

[experiment.train.autogluon_fit_kwargs.hyperparameters.NN_TORCH]
num_epochs = 10

[experiment.train.autogluon_fit_kwargs.hyperparameter_tune_kwargs]
searcher = "random"
scheduler = "local"
num_trials = 10

[experiment.extend]
save_path = "AutogluonModels/experiment/"
new_save_path = "AutogluonModels/experiment_extended/"

[experiment.extend.autogluon_fit_kwargs]
time_limit = 60

[experiment.extend.autogluon_fit_kwargs.hyperparameters.CAT]
iterations = 50

[experiment.extend.autogluon_fit_kwargs.hyperparameter_tune_kwargs]
searcher = "random"
scheduler = "local"
num_trials = 5

# ==============================================================================
# PROD (Maximum predictive accuracy, production ensemble, full refit)
# ==============================================================================
[prod]
log_to_file = true

[prod.train]
target_column = "target"
save_path = "AutogluonModels/prod/"

[prod.train.autogluon_fit_kwargs]
time_limit = 300
presets = "best_quality"
num_bag_folds = 8
num_bag_sets = 1
num_stack_levels = 2

[prod.refit]
save_path = "AutogluonModels/prod/"
new_save_path = "AutogluonModels/prod_refit/"
model = "best"

[prod.predict]
model = "best"
```
