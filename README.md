# Engine Predictive Maintenance (MLOps)

Estimates whether an engine requires maintenance from six sensor readings (speed, three pressures, two
temperatures) and ranks engines by risk, so that a maintenance crew knows which to inspect first.
Every push to `main` retrains the model with GitHub Actions and commits the best one back to this
repository, where the Streamlit app loads it.

**Live app:** https://engine-predictive-maintenance-navdeep-kumar.streamlit.app

## Repository structure

```
engine_project/
    data/engine_data.csv             registered dataset (19,535 readings, supplied with the project brief)
    model_building/
        data_register.py             validates the dataset and prints a summary
        prep.py                      cleaning and stratified train/test split
        train.py                     tunes six algorithms, logs to MLflow, saves the best model
    model/                           committed by the pipeline
        best_model.joblib
        model_metadata.json
        model_comparison.csv
    deployment/
        app.py                       Streamlit app
        requirements.txt             app dependencies
    requirements.txt                 pipeline dependencies
.github/workflows/pipeline.yml       GitHub Actions workflow
```

## Pipeline

`register-dataset` -> `data-prep` -> `model-training`

1. **register-dataset** checks the expected columns, types, target and value ranges, and uploads the CSV as an artifact.
2. **data-prep** cleans the data, splits it 80/20 and uploads the `data-splits` artifact.
3. **model-training** downloads `data-splits`, tunes six algorithms with every combination logged to MLflow,
   evaluates them on the test set and commits the best model to `main`.

## Run locally (Python 3.11)

```bash
pip install -r engine_project/requirements.txt
python engine_project/model_building/data_register.py
python engine_project/model_building/prep.py
SPLITS_DIR=engine_project/data/processed python engine_project/model_building/train.py
pip install -r engine_project/deployment/requirements.txt
streamlit run engine_project/deployment/app.py
```

The model is decision support. It ranks engines by risk and does not replace an inspection.
