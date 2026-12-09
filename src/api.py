"""Score one claim. Local use only (no auth). Run: uvicorn api:app --app-dir src"""
from datetime import date
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator
from features import build

app = FastAPI(title="Claim risk API")
bundle = joblib.load("models/production.joblib")


class Claim(BaseModel):
    policy_start_date: date
    accident_date: date
    report_date: date
    claim_amount: float = Field(gt=0, le=1_000_000)
    annual_premium: float = Field(ge=1, le=100_000)
    customer_age: int = Field(ge=16, le=110)
    previous_claims: int = Field(ge=0, le=50)
    accident_type: Literal["collision", "theft", "fire", "weather"]
    has_witness: Literal["yes", "no"]

    @model_validator(mode="after")
    def dates_in_order(self):
        if not self.policy_start_date <= self.accident_date <= self.report_date:
            raise ValueError("dates must run: policy start, accident, report")
        return self


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(claim: Claim):
    X = build(pd.DataFrame([claim.model_dump()]))[bundle["columns"]]
    p = float(bundle["model"].predict_proba(X)[0, 1])
    return {"risk_score": round(p, 4),
            "priority": "review_first" if p >= bundle["threshold"] else "standard"}
