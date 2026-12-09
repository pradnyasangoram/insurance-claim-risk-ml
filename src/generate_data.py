"""Create synthetic claims with a few deliberate data problems."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate(n=8000, seed=42, shift=False):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    accident = start + pd.to_timedelta(rng.integers(1, 365, n), unit="D")
    reported = accident + pd.to_timedelta(rng.poisson(4, n), unit="D")
    premium = rng.normal(1200, 300, n).clip(300).round(2)
    amount = rng.lognormal(8.0, 0.8, n).round(2) * (1.6 if shift else 1.0)
    prior = rng.poisson(0.6, n)
    witness = rng.choice(["yes", "no"], n, p=[0.6, 0.4])
    days_in = (accident - start).days
    # planted pattern: combinations matter, so tree models have something to find
    logit = (-4.0 + 0.7 * prior + 0.8 * (witness == "no")
             + 3.2 * ((days_in < 60) & (amount > 4000))
             + 2.0 * ((witness == "no") & (amount > 6000)))
    fraud = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    df = pd.DataFrame({
        "claim_id": [f"C{i:06d}" for i in range(n)],
        "policy_start_date": start,
        "accident_date": accident,
        "report_date": reported,
        "claim_amount": amount.round(2),
        "annual_premium": premium,
        "customer_age": rng.integers(18, 85, n),
        "previous_claims": prior,
        "accident_type": rng.choice(["collision", "theft", "fire", "weather"], n),
        "has_witness": witness,
        "is_fraud": fraud,
    })
    # deliberate problems for the quality stage to find
    df.loc[rng.choice(n, 40, replace=False), "customer_age"] = np.nan
    df.loc[rng.choice(n, 10, replace=False), "claim_amount"] = -1
    return pd.concat([df, df.sample(25, random_state=seed)], ignore_index=True)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    generate().to_csv("data/claims.csv", index=False)
    generate(n=2000, seed=7, shift=True).to_csv("data/claims_new.csv", index=False)
    print("wrote data/claims.csv and data/claims_new.csv")
