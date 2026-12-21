"""Feature engineering used by the severity models."""

from __future__ import annotations

import pandas as pd

#: Numeric inputs to the baseline linear regression (plus group dummies).
LINEAR_FEATURES: list[str] = [
    "ltv",
    "occ",
    "year_built",
    "occ_change",
    "noi_change_pct",
    "loan_age_days",
]

#: Numeric inputs to the primary XGBoost model (plus group and MSA dummies).
XGB_NUMERIC_FEATURES: list[str] = [
    *LINEAR_FEATURES,
    "loan_size_mm",
    "noi_at_orig",
    "occ_at_orig",
]

#: Delinquency status flags. These describe distress already under way, so
#: they are excluded from the primary model and used only as a robustness check.
DELINQUENCY_FLAGS: list[str] = ["is_30d", "is_90d"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add change-based and seasoning features.

    - ``occ_change``: current occupancy minus occupancy at origination.
    - ``noi_change_pct``: percent change in NOI since origination.
    - ``loan_age_days``: days between ``orig_date`` and ``end_date``.

    Args:
        df: Frame with ``occ``, ``occ_at_orig``, ``noi``, ``noi_at_orig``,
            ``orig_date`` and ``end_date`` columns.

    Returns:
        A copy of ``df`` with the three new columns.
    """
    out = df.copy()
    out["occ_change"] = out["occ"] - out["occ_at_orig"]
    out["noi_change_pct"] = (out["noi"] - out["noi_at_orig"]) / out["noi_at_orig"]
    out["loan_age_days"] = (
        pd.to_datetime(out["end_date"]) - pd.to_datetime(out["orig_date"])
    ).dt.days
    return out
