import pytest
import pandas as pd
import numpy as np

from analyst_toolkit import detect_outliers


def test_iqr_detection():
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100]
    })

    report = detect_outliers(df, method="iqr")

    assert len(report) == 1
    assert report.iloc[0]["value"] == 100
    assert report.iloc[0]["lower_bound"] == pytest.approx(7.5)
    assert report.iloc[0]["upper_bound"] == pytest.approx(17.5)


def test_zscore_detection():
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14] * 10 + [100]
    })

    report = detect_outliers(df, method="zscore")

    assert len(report) == 1
    assert report.iloc[0]["value"] == 100


def test_no_outliers():
    df = pd.DataFrame({"sales": [10, 11, 12, 13, 14]})

    assert detect_outliers(df, method="iqr").empty
    assert detect_outliers(df, method="zscore").empty


def test_constant_column():
    df = pd.DataFrame({"sales": [100] * 5})

    assert detect_outliers(df, method="iqr").empty
    assert detect_outliers(df, method="zscore").empty


def test_missing_values():
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100, np.nan]
    })

    report = detect_outliers(df)

    assert len(report) == 1
    assert report.iloc[0]["value"] == 100


def test_empty_dataframe():
    assert detect_outliers(pd.DataFrame()).empty


def test_non_numeric_columns():
    df = pd.DataFrame({"name": ["Marco", "Anna", "Luca"]})

    assert detect_outliers(df).empty


def test_column_selection():
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100],
        "costs": [10, 11, 12, 13, 14, 200]
    })

    report = detect_outliers(df, columns=["sales"])

    assert len(report) == 1
    assert report.iloc[0]["column"] == "sales"


def test_custom_threshold():
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100]
    })

    assert len(detect_outliers(df, threshold=1.5)) == 1
    assert detect_outliers(df, threshold=100).empty


def test_invalid_method():
    df = pd.DataFrame({"sales": [10, 20, 30]})

    with pytest.raises(ValueError):
        detect_outliers(df, method="invalid")


def test_invalid_threshold():
    df = pd.DataFrame({"sales": [10, 20, 30]})

    with pytest.raises(ValueError):
        detect_outliers(df, threshold=-1)


def test_invalid_column():
    df = pd.DataFrame({"sales": [10, 20, 30]})

    with pytest.raises(ValueError):
        detect_outliers(df, columns=["missing_column"])


def test_infinite_values():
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
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 14, 100]
    })

    original_df = df.copy(deep=True)

    detect_outliers(df)

    pd.testing.assert_frame_equal(original_df, df)