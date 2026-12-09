"""Population Stability Index (PSI) between training data and new claims."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from features import build


def psi(expected, actual, bins=10):
    edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.array([-np.inf, np.nanmean(expected), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected.dropna(), edges)[0] / max(expected.count(), 1)
    a = np.histogram(actual.dropna(), edges)[0] / max(actual.count(), 1)
    e, a = e.clip(1e-4), a.clip(1e-4)
    return float(np.sum((a - e) * np.log(a / e)))


def check(path="data/claims_new.csv"):
    ref = joblib.load("models/production.joblib")["reference"]
    new = pd.read_csv(path).drop_duplicates("claim_id")
    new = new[new["claim_amount"] > 0]
    X = build(new)
    scores = {c: round(psi(ref[c], X[c]), 3) for c in ref.columns}
    drifted = [c for c, v in scores.items() if v > 0.2]
    report = {"psi": scores, "drifted": drifted, "propose_retraining": bool(drifted)}
    Path("reports/drift.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
