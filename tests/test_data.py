import pandas as pd
import pytest

from cmbs_severity import (
    GROUP_MIXED,
    GROUP_NON_OFFICE,
    GROUP_OFFICE,
    assign_property_group,
    filter_valid_severity,
    load_merged,
)


def test_filter_valid_severity_drops_out_of_range():
    df = pd.DataFrame({"severity": [-0.1, 0.0, 0.5, 1.0, 1.2]})
    out = filter_valid_severity(df)
    assert out["severity"].tolist() == [0.0, 0.5, 1.0]


def test_assign_property_group_rules():
    df = pd.DataFrame(
        {
            "cssaproptype": ["OF", "MU", "MU", "RT", "MU"],
            "proptypelong": ["Suburban", "Office/Retail", "Retail/Residential", None, None],
        }
    )
    assert assign_property_group(df).tolist() == [
        GROUP_OFFICE,
        GROUP_MIXED,  # MU with office in the long description
        GROUP_NON_OFFICE,  # MU without office is not an office group
        GROUP_NON_OFFICE,
        GROUP_NON_OFFICE,  # missing description must not crash or count as office
    ]


def test_office_match_is_case_insensitive():
    df = pd.DataFrame({"cssaproptype": ["MU"], "proptypelong": ["OFFICE/Retail"]})
    assert assign_property_group(df).iloc[0] == GROUP_MIXED


@pytest.fixture(scope="module")
def merged() -> pd.DataFrame:
    return load_merged()


def test_merged_severity_is_bounded(merged):
    assert merged["severity"].between(0, 1).all()


def test_group_counts_match_notebook(merged):
    # Sample sizes reported in notebooks/01-office-distress.ipynb
    counts = merged["group"].value_counts()
    assert counts[GROUP_OFFICE] == 6_880
    assert counts[GROUP_MIXED] == 920
    assert counts[GROUP_NON_OFFICE] == 31_791


def test_group_means_match_notebook(merged):
    # Saved output of notebooks/01-office-distress.ipynb, cell "compute average severity"
    means = merged.groupby("group")["severity"].mean()
    assert means[GROUP_OFFICE] == pytest.approx(0.1013, abs=5e-5)
    assert means[GROUP_MIXED] == pytest.approx(0.0775, abs=5e-5)
    assert means[GROUP_NON_OFFICE] == pytest.approx(0.0579, abs=5e-5)
