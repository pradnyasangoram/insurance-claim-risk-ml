"""Run the YAML data quality rules, then quarantine bad rows."""
import json
from pathlib import Path
import pandas as pd
import yaml


def failing(df, r):
    s = df[r["column"]]
    check = r["check"]
    if check == "not_null":
        return s.isna()
    if check == "unique":
        return s.duplicated(keep="first")
    if check == "between":  # nulls are left to not_null rules
        return s.notna() & ~s.between(r["min"], r["max"])
    if check == "in_set":
        return s.notna() & ~s.isin(r["values"])
    if check == "on_or_after":
        return pd.to_datetime(s) < pd.to_datetime(df[r["other"]])
    raise ValueError(f"unknown check: {check}")


def run(path="data/claims.csv", rules_path="rules/dq_rules.yaml"):
    df = pd.read_csv(path)
    rules = yaml.safe_load(Path(rules_path).read_text())["rules"]
    bad = pd.Series(False, index=df.index)
    results = []
    for r in rules:
        mask = failing(df, r)
        results.append({"id": r["id"], "column": r["column"], "check": r["check"],
                        "severity": r["severity"], "failed_rows": int(mask.sum())})
        if r["severity"] == "critical":
            bad |= mask
    clean = df[~bad]
    report = {
        "rows": len(df),
        "quarantined": int(bad.sum()),
        "quarantine_rate": round(float(bad.mean()), 4),
        "passed": bool(bad.mean() <= 0.02 and len(clean) > 0),  # gate: at most 2% bad
        "results": results,
    }
    Path("reports").mkdir(exist_ok=True)
    clean.to_csv("data/claims_clean.csv", index=False)
    df[bad].to_csv("data/claims_quarantine.csv", index=False)
    Path("reports/dq_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
