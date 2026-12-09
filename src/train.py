"""Train, compare with a baseline, pick a threshold, save a candidate model."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import NOT_USED, build


def main_model(pos_weight):
    try:
        from xgboost import XGBClassifier
        return "xgboost", XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr")
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return "sklearn_hist_gb", HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.03, max_iter=150, class_weight="balanced")


def train(path="data/claims_clean.csv"):
    df = pd.read_csv(path).sort_values("report_date").reset_index(drop=True)
    X, y = build(df).drop(columns=NOT_USED), df["is_fraud"]
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)  # time split: train / validate / test
    Xtr, ytr, Xva, yva, Xte, yte = X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:]

    base = make_pipeline(SimpleImputer(), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=1000))
    name, model = main_model((ytr == 0).sum() / (ytr == 1).sum())
    candidates = {"logistic_baseline": base, name: model}
    val = {}
    for k, m in candidates.items():
        m.fit(Xtr, ytr)
        val[k] = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
    best = max(val, key=val.get)
    model = candidates[best]

    p_val = model.predict_proba(Xva)[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    threshold = float(grid[np.argmax([f1_score(yva, p_val >= t) for t in grid])])

    p = model.predict_proba(Xte)[:, 1]
    pred = p >= threshold
    metrics = {
        "model": best,
        "threshold": round(threshold, 2),
        "validation_pr_auc": {k: round(float(v), 3) for k, v in val.items()},
        "test": {
            "fraud_rate": round(float(yte.mean()), 3),
            "precision": round(float(precision_score(yte, pred, zero_division=0)), 3),
            "recall": round(float(recall_score(yte, pred)), 3),
            "f1": round(float(f1_score(yte, pred)), 3),
            "roc_auc": round(float(roc_auc_score(yte, p)), 3),
            "pr_auc": round(float(average_precision_score(yte, p)), 3),
        },
    }
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "columns": list(X.columns),
                 "reference": Xtr}, "models/candidate.joblib")
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2))
    try:
        import mlflow
        mlflow.set_experiment("claim-risk")
        with mlflow.start_run():
            mlflow.log_param("model", best)
            mlflow.log_param("threshold", threshold)
            mlflow.log_metrics(metrics["test"])
            mlflow.log_artifact("models/candidate.joblib")
    except ImportError:
        pass
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
