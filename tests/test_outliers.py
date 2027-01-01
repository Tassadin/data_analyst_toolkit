import pytest
import pandas as pd
import numpy as np

from analyst_toolkit import detect_outliers


def test_iqr_detection():
    # Verify that IQR identifies the value 100 and calculates the expected lower and upper bounds.
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100]
    })

    report = detect_outliers(df, method="iqr")

    assert len(report) == 1
    assert report.iloc[0]["value"] == 100
    assert report.iloc[0]["lower_bound"] == pytest.approx(7.5)
    assert report.iloc[0]["upper_bound"] == pytest.approx(17.5)


def test_zscore_detection():
    # Verify that Z-score identifies the value 100 in a sample with 51 observations.
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14] * 10 + [100]
    })

    report = detect_outliers(df, method="zscore")

    assert len(report) == 1
    assert report.iloc[0]["value"] == 100


def test_no_outliers():
    # Verify that neither method flags outliers in a small set of evenly spaced values.
    df = pd.DataFrame({"sales": [10, 11, 12, 13, 14]})

    assert detect_outliers(df, method="iqr").empty
    assert detect_outliers(df, method="zscore").empty


def test_constant_column():
    # Verify that constant columns do not generate outliers with either method.
    df = pd.DataFrame({"sales": [100] * 5})

    assert detect_outliers(df, method="iqr").empty
    assert detect_outliers(df, method="zscore").empty


def test_missing_values():
    # Verify that missing values are excluded without preventing detection of a genuine outlier.
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100, np.nan]
    })

    report = detect_outliers(df)

    assert len(report) == 1
    assert report.iloc[0]["value"] == 100


def test_empty_dataframe():
    # Verify that an empty DataFrame produces an empty outlier report.
    assert detect_outliers(pd.DataFrame()).empty


def test_non_numeric_columns():
    # Verify that non-numeric columns are skipped during automatic column selection.
    df = pd.DataFrame({"name": ["Marco", "Anna", "Luca"]})

    assert detect_outliers(df).empty


def test_column_selection():
    # Verify that explicit column selection analyzes sales and ignores costs.
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100],
        "costs": [10, 11, 12, 13, 14, 200]
    })

    report = detect_outliers(df, columns=["sales"])

    assert len(report) == 1
    assert report.iloc[0]["column"] == "sales"


def test_custom_threshold():
    # Verify that increasing the IQR threshold can prevent an otherwise flagged observation.
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100]
    })

    assert len(detect_outliers(df, threshold=1.5)) == 1
    assert detect_outliers(df, threshold=100).empty


def test_invalid_method():
    # Verify that an unsupported detection method raises ValueError.
    df = pd.DataFrame({"sales": [10, 20, 30]})

    with pytest.raises(ValueError):
        detect_outliers(df, method="invalid")


def test_invalid_threshold():
    # Verify that a negative threshold raises ValueError.
    df = pd.DataFrame({"sales": [10, 20, 30]})

    with pytest.raises(ValueError):
        detect_outliers(df, threshold=-1)


def test_invalid_column():
    # Verify that a nonexistent selected column raises ValueError.
    df = pd.DataFrame({"sales": [10, 20, 30]})

    with pytest.raises(ValueError):
        detect_outliers(df, columns=["missing_column"])


def test_infinite_values():
    # Verify that positive and negative infinity are excluded from outlier calculations.
    df = pd.DataFrame({
        "sales": [
            10, 11, 12, 13, 14, 100,
            np.inf, -np.inf
        ]
    })

    report = detect_outliers(df)

    assert len(report) == 1
    assert report.iloc[0]["value"] == 100


def test_original_dataframe_unchanged():
    # Verify that outlier detection leaves the original DataFrame unchanged.
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100]
    })

    original_df = df.copy(deep=True)

    detect_outliers(df)

    pd.testing.assert_frame_equal(original_df, df)