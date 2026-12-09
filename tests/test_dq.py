import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from dq import failing


def test_unique_flags_second_copy():
    df = pd.DataFrame({"claim_id": ["a", "a", "b"]})
    assert failing(df, {"column": "claim_id", "check": "unique"}).tolist() == [False, True, False]


def test_between_flags_negative_amount():
    df = pd.DataFrame({"claim_amount": [-1, 100]})
    rule = {"column": "claim_amount", "check": "between", "min": 0.01, "max": 10**6}
    assert failing(df, rule).tolist() == [True, False]
