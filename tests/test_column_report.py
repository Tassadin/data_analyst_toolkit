import pytest
import pandas as pd
import numpy as np

from analyst_toolkit import column_report


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "name": ["Marco", "Anna", "Marco", "Luca"],
        "sales": [100, np.nan, 100, 300],
        "city": ["Napoli", None, "Napoli", "Roma"]
    })


def test_column_report_structure(sample_df):
    # Verify that the column report has one row per input column and the expected seven fields.
    report = column_report(sample_df)

    assert isinstance(report, pd.DataFrame)
    assert report.shape == (3, 7)

    assert list(report.columns) == [
        "column",
        "dtype",
        "non_missing",
        "missing_values",
        "missing_percentage",
        "unique_values",
        "duplicate_values"
    ]


def test_column_names(sample_df):
    # Verify that the report preserves the original column names and order.
    report = column_report(sample_df)

    assert list(report["column"]) == list(sample_df.columns)


def test_column_dtypes(sample_df):
    # Verify that reported data types match the original DataFrame data types.
    report = column_report(sample_df)

    assert list(report["dtype"]) == list(
        sample_df.dtypes.astype(str)
    )


def test_column_non_missing(sample_df):
    # Verify that non-missing values are counted correctly for each column.
    report = column_report(sample_df).set_index("column")

    assert report.loc["name", "non_missing"] == 4
    assert report.loc["sales", "non_missing"] == 3
    assert report.loc["city", "non_missing"] == 3


def test_column_missing_values(sample_df):
    # Verify that missing values are counted correctly for each column.
    report = column_report(sample_df).set_index("column")

    assert report.loc["name", "missing_values"] == 0
    assert report.loc["sales", "missing_values"] == 1
    assert report.loc["city", "missing_values"] == 1


def test_column_missing_percentage(sample_df):
    # Verify that one missing value out of four gives a missing rate of 25%.
    report = column_report(sample_df).set_index("column")

    assert report.loc["sales", "missing_percentage"] == 25
    assert report.loc["city", "missing_percentage"] == 25


def test_unique_values(sample_df):
    # Verify that distinct non-missing values are counted correctly.
    report = column_report(sample_df).set_index("column")

    assert report.loc["name", "unique_values"] == 3
    assert report.loc["sales", "unique_values"] == 2
    assert report.loc["city", "unique_values"] == 2


def test_duplicate_values(sample_df):
    # Verify that repetitions beyond the first occurrence are counted, excluding missing values.
    report = column_report(sample_df).set_index("column")

    assert report.loc["name", "duplicate_values"] == 1
    assert report.loc["sales", "duplicate_values"] == 1
    assert report.loc["city", "duplicate_values"] == 1


def test_empty_column_report():
    # Verify that columns without rows are retained and report zero counts and percentages.
    df = pd.DataFrame(columns=["A", "B"])

    report = column_report(df)

    assert report.shape == (2, 7)
    assert report["missing_percentage"].sum() == 0
    assert report["non_missing"].sum() == 0


def test_all_missing_column():
    # Verify that an entirely missing column reports 100% missing and no distinct or repeated values.
    df = pd.DataFrame({"A": [None, None, None]})

    report = column_report(df).set_index("column")

    assert report.loc["A", "missing_values"] == 3
    assert report.loc["A", "missing_percentage"] == 100
    assert report.loc["A", "unique_values"] == 0
    assert report.loc["A", "duplicate_values"] == 0


def test_column_report_unchanged(sample_df):
    # Verify that generating a column report leaves the original DataFrame unchanged.
    original_df = sample_df.copy(deep=True)

    column_report(sample_df)

    pd.testing.assert_frame_equal(sample_df, original_df)