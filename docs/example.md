# End-to-End Demo Workflow

This example demonstrates the complete interactive workflow using the `dynagluon` CLI. It mirrors the process outlined in the included `run_demo.sh` script, showing how to progressively build, evaluate, and deploy an AutoML model using environments.

## The Configuration and Data
For this demo, we use:
- **Configuration**: `config_demo.yaml`
- **Dataset**: `iris.csv`

The environment variable `ENV_FOR_DYNACONF` is used to switch between different experiment profiles defined in the configuration without changing code.

---

## Step 1: Baseline Single Fit
We start by running a baseline experiment (Experiment 1). This usually trains a subset of simple models like Trees.

```bash
export ENV_FOR_DYNACONF=experiment1
pixi run dynagluon train --config config_demo.yaml --data iris.csv
```

You can inspect the leaderboard for this run using:
```bash
pixi run python show_leaderboard.py AutogluonModels/exp1
```

---

## Step 2: Extend Baseline
Next, we extend our baseline by adding more models (e.g., PyTorch Neural Networks or extra boosting rounds). We isolate this into a new directory (`exp2`) so we don't overwrite the original baseline.

```bash
export ENV_FOR_DYNACONF=experiment2
pixi run dynagluon extend --model-path AutogluonModels/exp1 \
                          --config config_demo.yaml \
                          --output-dir AutogluonModels/exp2
```

---

## Step 3: Foundation Model (Mitra)
We can go even further by extending the `exp2` run to include a Tabular Foundation Model (like Mitra) and generating ensembles.

```bash
export ENV_FOR_DYNACONF=experiment3
pixi run dynagluon extend --model-path AutogluonModels/exp2 \
                          --config config_demo.yaml \
                          --output-dir AutogluonModels/exp3
```

---

## Step 4: Production Refit
Once we're happy with the best model found in `exp3`, we can refit it on 100% of the training data (skipping cross-validation overhead) to prepare it for production.

```bash
export ENV_FOR_DYNACONF=prod
pixi run dynagluon refit --model-path AutogluonModels/exp3 \
                         --config config_demo.yaml \
                         --output-dir AutogluonModels/prod_refit
```

---

## Step 5: Batch Inference
Finally, we can serve batch predictions using our production-ready, refitted model.

```bash
export ENV_FOR_DYNACONF=prod
pixi run dynagluon predict --model-path AutogluonModels/prod_refit \
                           --config config_demo.yaml \
                           --data iris.csv \
                           --output predictions.csv
```

Your final inferences will now be stored in `predictions.csv`.
