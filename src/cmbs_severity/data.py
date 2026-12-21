"""Load, merge and label the loan and property tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

GROUP_OFFICE = "Office"
GROUP_MIXED = "Mixed-Use w/ Office"
GROUP_NON_OFFICE = "Non-Office"


def load_raw(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ``loan_data.csv`` and ``property_data.csv``.

    Args:
        data_dir: Folder holding the raw CSVs.

    Returns:
        A ``(loan_data, property_data)`` tuple.
    """
    loan_data = pd.read_csv(data_dir / "loan_data.csv")
    property_data = pd.read_csv(data_dir / "property_data.csv")
    return loan_data, property_data


def filter_valid_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows whose severity lies in the valid [0, 1] range."""
    return df[(df["severity"] >= 0) & (df["severity"] <= 1)]


def assign_property_group(df: pd.DataFrame) -> pd.Series:
    """Label each row Office, Mixed-Use w/ Office, or Non-Office.

    Office uses the shorthand ``cssaproptype == 'OF'``. Mixed-use needs the
    detailed ``proptypelong`` field too, so that only ``MU`` properties that
    actually contain office space are counted. Everything else is Non-Office.

    Args:
        df: Frame with ``cssaproptype`` and ``proptypelong`` columns.

    Returns:
        A string Series aligned to ``df.index``.
    """
    is_office = df["cssaproptype"] == "OF"
    is_mixed = (df["cssaproptype"] == "MU") & df["proptypelong"].str.contains(
        "office", case=False, na=False
    )
    group = pd.Series(GROUP_NON_OFFICE, index=df.index)
    group[is_office] = GROUP_OFFICE
    group[is_mixed] = GROUP_MIXED
    return group


def load_merged(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load both tables, left-join on ``propname``, filter severity, add ``group``.

    This is the analysis frame both notebooks start from.
    """
    loan_data, property_data = load_raw(data_dir)
    merged = loan_data.merge(property_data, on="propname", how="left")
    merged = filter_valid_severity(merged).copy()
    merged["group"] = assign_property_group(merged)
    return merged
