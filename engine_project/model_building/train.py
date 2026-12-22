"""Model training with hyperparameter tuning and MLflow experiment tracking.

Run from the repository root (after prep.py):  python engine_project/model_building/train.py
Reads the splits from SPLITS_DIR (the downloaded "data-splits" workflow artifact), tunes six
tree-based classifiers, logs every run to MLflow and saves the best model to engine_project/model/
so the workflow can commit it to the repository.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
N_ITER = 20          # parameter combinations sampled per algorithm
CV_FOLDS = 5
SELECTION_METRIC = "roc_auc"
SPLITS_DIR = Path(os.getenv("SPLITS_DIR", "workflow_artifacts/data-splits"))
MODEL_DIR = Path("engine_project") / "model"
EXPERIMENT = "engine-predictive-maintenance"

# ---------------------------------------------------------------- MLflow setup
# In GitHub Actions MLFLOW_TRACKING_URI points to the MLflow server started by the workflow;
# locally it falls back to a file store in ./mlruns.
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri()))
mlflow.set_experiment(EXPERIMENT)
print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")

# ---------------------------------------------------------------- Load the splits from the artifact
Xtrain = pd.read_csv(SPLITS_DIR / "Xtrain.csv")
Xtest = pd.read_csv(SPLITS_DIR / "Xtest.csv")
ytrain = pd.read_csv(SPLITS_DIR / "ytrain.csv").squeeze("columns")
ytest = pd.read_csv(SPLITS_DIR / "ytest.csv").squeeze("columns")
print(f"Loaded splits from {SPLITS_DIR}: train {Xtrain.shape} | test {Xtest.shape}")

# ---------------------------------------------------------------- Models and parameter spaces
MODELS = {
    "DecisionTree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"max_depth": [3, 4, 5, 6, 8, 10, None],
         "min_samples_split": [2, 10, 20, 50, 100],
         "min_samples_leaf": [1, 5, 10, 20, 50, 100],
         "criterion": ["gini", "entropy"]},
    ),
    "Bagging": (
        BaggingClassifier(estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                          random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [50, 100, 200],
         "max_samples": [0.5, 0.7, 1.0],
         "max_features": [0.6, 0.8, 1.0],
         "estimator__max_depth": [4, 6, 8, 10, None],
         "estimator__min_samples_leaf": [1, 10, 30]},
    ),
    "RandomForest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [100, 200, 300],
         "max_depth": [4, 6, 8, 10, None],
         "min_samples_leaf": [1, 5, 10, 20, 50],
         "max_features": ["sqrt", 0.5, None]},
    ),
    "AdaBoost": (
        AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=RANDOM_STATE),
        {"n_estimators": [50, 100, 200, 300],
         "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
         "estimator__max_depth": [1, 2, 3]},
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [100, 200, 300],
         "learning_rate": [0.01, 0.05, 0.1],
         "max_depth": [2, 3, 4, 5],
         "subsample": [0.7, 0.85, 1.0],
         "min_samples_leaf": [1, 10, 30]},
    ),
    "XGBoost": (
        XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                      random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [100, 200, 300, 500],
         "max_depth": [2, 3, 4, 5, 6],
         "learning_rate": [0.01, 0.03, 0.05, 0.1],
         "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.7, 0.85, 1.0],
         "min_child_weight": [1, 5, 10],
         "reg_lambda": [1, 5, 10]},
    ),
}
SCORING = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall",
           "precision": "precision", "accuracy": "accuracy"}
CV = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def evaluate(model, X, y):
    """Classification metrics with Faulty (1) as the positive class."""
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba)}


def clean(params):
    """Make parameter values MLflow-friendly (None -> 'None')."""
    return {k: ("None" if v is None else v) for k, v in params.items()}


results, fitted = [], {}
run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
trigger = os.getenv("GITHUB_EVENT_NAME", "local")

# ---------------------------------------------------------------- Naive baseline (reference only)
with mlflow.start_run(run_name=f"Baseline-AlwaysFaulty-{run_stamp}"):
    baseline = DummyClassifier(strategy="most_frequent").fit(Xtrain, ytrain)
    base_test = evaluate(baseline, Xtest, ytest)
    mlflow.set_tags({"algorithm": "Baseline", "trigger": trigger})
    mlflow.log_param("strategy", "most_frequent")
    mlflow.log_metrics({f"test_{k}": v for k, v in base_test.items()})
    results.append({"model": "Baseline (always faulty)", "cv_roc_auc": 0.5, "cv_f1": np.nan,
                    "fit_seconds": 0.0, **{f"test_{k}": v for k, v in base_test.items()}})
print(f"\nBaseline (always faulty): test F1 {base_test['f1']:.4f} | ROC-AUC {base_test['roc_auc']:.4f}")

# ---------------------------------------------------------------- Tune, log and evaluate each model
for name, (estimator, param_space) in MODELS.items():
    print(f"\n{'=' * 70}\nTuning {name} ({N_ITER} combinations x {CV_FOLDS} folds)")
    search = RandomizedSearchCV(estimator, param_space, n_iter=N_ITER, scoring=SCORING,
                                refit=SELECTION_METRIC, cv=CV, n_jobs=-1,
                                random_state=RANDOM_STATE, return_train_score=True)
    with mlflow.start_run(run_name=f"{name}-{run_stamp}") as parent:
        mlflow.set_tags({"algorithm": name, "tuning": "RandomizedSearchCV", "trigger": trigger})
        mlflow.log_params({"n_iter": N_ITER, "cv_folds": CV_FOLDS, "selection_metric": SELECTION_METRIC,
                           "train_rows": len(Xtrain), "test_rows": len(Xtest),
                           "search_space": json.dumps({k: [str(v) for v in vals]
                                                       for k, vals in param_space.items()})})
        start = time.time()
        search.fit(Xtrain, ytrain)
        fit_seconds = time.time() - start

        # Every tuned parameter combination is logged as a nested run
        cv = search.cv_results_
        for i, params in enumerate(cv["params"]):
            with mlflow.start_run(run_name=f"{name}-combo-{i:02d}", nested=True):
                mlflow.set_tag("algorithm", name)
                mlflow.log_params(clean(params))
                mlflow.log_metrics({f"cv_{m}": cv[f"mean_test_{m}"][i] for m in SCORING})
                mlflow.log_metrics({f"cv_{m}_std": cv[f"std_test_{m}"][i] for m in SCORING})
                mlflow.log_metric("train_roc_auc", cv["mean_train_roc_auc"][i])

        # Best combination: parameters, CV scores, train and test metrics
        best = search.best_estimator_
        bi = search.best_index_
        train_m, test_m = evaluate(best, Xtrain, ytrain), evaluate(best, Xtest, ytest)
        mlflow.log_params({f"best_{k}": v for k, v in clean(search.best_params_).items()})
        mlflow.log_metrics({f"cv_{m}": cv[f"mean_test_{m}"][bi] for m in SCORING})
        mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
        mlflow.log_metric("fit_seconds", fit_seconds)
        report = classification_report(ytest, best.predict(Xtest), digits=3,
                                       target_names=["Normal (0)", "Faulty (1)"])
        mlflow.log_text(report, "classification_report.txt")
        mlflow.log_text(str(confusion_matrix(ytest, best.predict(Xtest))), "confusion_matrix.txt")
        model_file = Path(f"{name}.joblib")
        joblib.dump(best, model_file)
        mlflow.log_artifact(str(model_file), artifact_path="model")
        model_file.unlink()

        fitted[name] = (best, search.best_params_, parent.info.run_id)
        results.append({"model": name, "cv_roc_auc": cv["mean_test_roc_auc"][bi],
                        "cv_f1": cv["mean_test_f1"][bi], "fit_seconds": fit_seconds,
                        **{f"test_{k}": v for k, v in test_m.items()}})
        print(f"Best params : {search.best_params_}")
        print(f"CV ROC-AUC  : {cv['mean_test_roc_auc'][bi]:.4f} (+/- {cv['std_test_roc_auc'][bi]:.4f})")
        print(f"Test        : " + " | ".join(f"{k} {v:.4f}" for k, v in test_m.items()))

# ---------------------------------------------------------------- Pick and save the best model
comparison = pd.DataFrame(results).set_index("model")
tuned = comparison.drop(index="Baseline (always faulty)")
best_name = tuned["cv_roc_auc"].idxmax()          # selected on CV, never on the test set
best_model, best_params, best_run_id = fitted[best_name]

print(f"\n{'=' * 70}\nModel comparison (sorted by CV ROC-AUC):")
print(comparison.sort_values("cv_roc_auc", ascending=False).round(4).to_string())
print(f"\nBest model: {best_name} (CV ROC-AUC {tuned.loc[best_name, 'cv_roc_auc']:.4f})")
print(classification_report(ytest, best_model.predict(Xtest), digits=3,
                            target_names=["Normal (0)", "Faulty (1)"]))

MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
comparison.round(4).to_csv(MODEL_DIR / "model_comparison.csv")
# Inspection-priority bands shown in the app, with the faulty rate observed on the test set, and the
# sensor ranges seen in training (used by the app for defaults and out-of-range warnings)
test_proba = best_model.predict_proba(Xtest)[:, 1]
risk_bands = {}
for band, low, high in [("High", 0.7, 1.01), ("Medium", 0.5, 0.7), ("Lower", 0.0, 0.5)]:
    in_band = (test_proba >= low) & (test_proba < high)
    risk_bands[band] = {"min_probability": low, "test_readings": int(in_band.sum()),
                        "share_pct": round(100 * float(in_band.mean()), 1),
                        "faulty_pct": round(100 * float(ytest[in_band].mean()), 1)}
feature_ranges = {c: {k: round(float(getattr(Xtrain[c], k)()), 4) for k in ("min", "median", "max")}
                  for c in Xtrain.columns}
metadata = {
    "best_model": best_name,
    "selection_metric": f"cv_{SELECTION_METRIC}",
    "best_params": clean(best_params),
    "cv_roc_auc": round(float(tuned.loc[best_name, "cv_roc_auc"]), 4),
    "test_metrics": {k.replace("test_", ""): round(float(v), 4)
                     for k, v in tuned.loc[best_name].items() if k.startswith("test_")},
    "features": list(Xtrain.columns),
    "feature_ranges": feature_ranges,
    "risk_bands": risk_bands,
    "mlflow_run_id": best_run_id,
    "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
(MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
with mlflow.start_run(run_id=best_run_id):
    mlflow.set_tag("selected_as_best", "true")
print(f"Saved {MODEL_DIR / 'best_model.joblib'}, model_metadata.json and model_comparison.csv")
