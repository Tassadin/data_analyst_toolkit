import pytest
import pandas as pd
import numpy as np

from analyst_toolkit import outlier_summary


@pytest.fixture
def sample_df():

    return pd.DataFrame({
        "sales": [10, 11, 12, 13, 14] * 10 + [100],
        "costs": [50] * 51
    })


def test_summary_structure(sample_df):
    # Verify that the summary has one row per numeric column and the expected six fields.

    report = outlier_summary(sample_df)

    assert isinstance(report, pd.DataFrame)
    assert report.shape == (2, 6)

    assert list(report.columns) == [
        "column",
        "valid_values",
        "iqr_outliers",
        "iqr_percentage",
        "zscore_outliers",
        "zscore_percentage"
    ]


def test_summary_counts(sample_df):
    # Verify that both methods report the expected counts, including zero for constant columns.

    report = outlier_summary(sample_df).set_index("column")

    assert report.loc["sales", "iqr_outliers"] == 1
    assert report.loc["sales", "zscore_outliers"] == 1

    assert report.loc["costs", "iqr_outliers"] == 0
    assert report.loc["costs", "zscore_outliers"] == 0


def test_valid_values():
    # Verify that NaN and infinities are excluded from the denominator used for both percentages.

    df = pd.DataFrame({
        "sales": (
            [10, 11, 12, 13, 14] * 10
            + [100, np.nan, np.inf, -np.inf]
        )
    })

    report = outlier_summary(df).set_index("column")

    assert report.loc["sales", "valid_values"] == 51

    assert report.loc["sales", "iqr_percentage"] == (
        pytest.approx(1.96)
    )

    assert report.loc["sales", "zscore_percentage"] == (
        pytest.approx(1.96)
    )


def test_all_missing():
    # Verify that a column with no valid observations reports zero counts and percentages.

    df = pd.DataFrame({
        "sales": [np.nan, np.nan, np.nan]
    })

    report = outlier_summary(df).set_index("column")

    assert report.loc["sales", "valid_values"] == 0
    assert report.loc["sales", "iqr_outliers"] == 0
    assert report.loc["sales", "zscore_outliers"] == 0
    assert report.loc["sales", "iqr_percentage"] == 0
    assert report.loc["sales", "zscore_percentage"] == 0


def test_empty_summary():
    # Verify that an empty dataset produces an empty summary with the expected six columns.

    df = pd.DataFrame()

    report = outlier_summary(df)

    assert report.empty
    assert report.shape == (0, 6)


def test_column_selection(sample_df):
    # Verify that the summary contains only the explicitly selected column.

    report = outlier_summary(
        sample_df,
        columns=["sales"]
    )

    assert list(report["column"]) == ["sales"]


def test_custom_thresholds(sample_df):
    # Verify that custom thresholds are passed to both detection methods.

    report = outlier_summary(
        sample_df,
        iqr_threshold=100,
        zscore_threshold=100
    )

    assert report["iqr_outliers"].sum() == 0
    assert report["zscore_outliers"].sum() == 0


def test_original_dataframe_unchanged(sample_df):
    # Verify that generating the summary does not modify the original DataFrame.

    original_df = sample_df.copy(deep=True)

    outlier_summary(sample_df)

    pd.testing.assert_frame_equal(
        original_df,
        sample_df
    )