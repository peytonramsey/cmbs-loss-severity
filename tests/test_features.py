import json
from pathlib import Path

import pandas as pd
import pytest

from cmbs_severity import (
    DELINQUENCY_FLAGS,
    LINEAR_FEATURES,
    XGB_NUMERIC_FEATURES,
    add_engineered_features,
)

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "02-severity-modeling.ipynb"


def test_engineered_features_math():
    df = pd.DataFrame(
        {
            "occ": [80.0],
            "occ_at_orig": [95.0],
            "noi": [900.0],
            "noi_at_orig": [1000.0],
            "orig_date": ["2020-01-01"],
            "end_date": ["2020-01-31"],
        }
    )
    out = add_engineered_features(df)
    assert out["occ_change"].iloc[0] == pytest.approx(-15.0)
    assert out["noi_change_pct"].iloc[0] == pytest.approx(-0.10)
    assert out["loan_age_days"].iloc[0] == 30


def test_add_engineered_features_does_not_mutate_input():
    df = pd.DataFrame(
        {
            "occ": [1.0],
            "occ_at_orig": [1.0],
            "noi": [1.0],
            "noi_at_orig": [1.0],
            "orig_date": ["2020-01-01"],
            "end_date": ["2020-01-02"],
        }
    )
    add_engineered_features(df)
    assert "occ_change" not in df.columns


def test_delinquency_flags_excluded_from_primary_features():
    # Leakage guard: delinquency status describes distress already under way.
    for flag in DELINQUENCY_FLAGS:
        assert flag not in LINEAR_FEATURES
        assert flag not in XGB_NUMERIC_FEATURES


def test_feature_lists_match_notebook():
    # The modeling notebook is the source of truth for reported results; keep src in sync.
    nb = json.loads(NOTEBOOK.read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert f"numeric_features = {LINEAR_FEATURES!r}" in code
    assert f"numeric_features = {XGB_NUMERIC_FEATURES!r}" in code
