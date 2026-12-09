"""Features use only what is known when the claim is filed (no leakage)."""
import pandas as pd

TYPES = ["collision", "theft", "fire", "weather"]

# Built but not used for training: they showed no signal (docs/project_guide.md, section 10).
# Leaving out age also avoids an age-based fairness risk. build() still makes them, so
# models trained before this change keep working.
NOT_USED = ["customer_age", "report_delay_days"] + [f"type_{t}" for t in TYPES]


def build(df):
    start = pd.to_datetime(df["policy_start_date"])
    accident = pd.to_datetime(df["accident_date"])
    report = pd.to_datetime(df["report_date"])
    X = pd.DataFrame(index=df.index)
    X["claim_amount"] = df["claim_amount"]
    X["amount_to_premium"] = df["claim_amount"] / df["annual_premium"]
    X["days_since_policy_start"] = (accident - start).dt.days
    X["report_delay_days"] = (report - accident).dt.days
    X["customer_age"] = df["customer_age"]
    X["previous_claims"] = df["previous_claims"]
    X["no_witness"] = (df["has_witness"] == "no").astype(int)
    for t in TYPES:
        X[f"type_{t}"] = (df["accident_type"] == t).astype(int)
    return X.astype(float)
