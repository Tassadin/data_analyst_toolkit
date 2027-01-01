import pytest
import pandas as pd
import numpy as np

from analyst_toolkit import inspect_data


@pytest.fixture
def sample_df():

    return pd.DataFrame({
        "name": ["Marco", "Anna", "Marco", "Luca"],
        "sales": [100, np.nan, 100, 300],
        "city": ["Napoli", None, "Napoli", "Roma"]
    })


def test_inspect_structure(sample_df):
    # Verify that the dataset overview has six metrics and the expected two columns.

    report = inspect_data(sample_df)

    assert isinstance(report, pd.DataFrame)
    assert list(report.columns) == ["Metric", "Value"]
    assert report.shape == (6, 2)


def test_dimensions(sample_df):
    # Verify that the row and column counts match the input DataFrame.

    report = inspect_data(sample_df)
    metrics = report.set_index("Metric")["Value"]

    assert metrics["rows"] == 4
    assert metrics["columns"] == 3


def test_duplicate_rows(sample_df):
    # Verify that one repeated row is counted as a duplicate.

    report = inspect_data(sample_df)
    metrics = report.set_index("Metric")["Value"]

    assert metrics["duplicate_rows"] == 1


def test_missing_values(sample_df):
    # Verify that the total number of missing cells is correct.

    report = inspect_data(sample_df)
    metrics = report.set_index("Metric")["Value"]

    assert metrics["missing_values"] == 2


def test_missing_percentage(sample_df):
    # Verify that two missing cells out of twelve give a missing rate of 16.67%.

    report = inspect_data(sample_df)
    metrics = report.set_index("Metric")["Value"]

    assert metrics["missing_percentage"] == pytest.approx(16.67)


def test_empty_dataframe():
    # Verify that an empty DataFrame reports zero dimensions and avoids division by zero.

    df = pd.DataFrame()

    report = inspect_data(df)
    metrics = report.set_index("Metric")["Value"]

    assert metrics["rows"] == 0
    assert metrics["columns"] == 0
    assert metrics["missing_percentage"] == 0


def test_all_missing():
    # Verify that a DataFrame containing only missing cells reports 100% missing values.

    df = pd.DataFrame({
        "A": [np.nan, np.nan],
        "B": [None, None]
    })

    report = inspect_data(df)
    metrics = report.set_index("Metric")["Value"]

    assert metrics["missing_values"] == 4
    assert metrics["missing_percentage"] == 100


def test_memory_usage(sample_df):
    # Verify that reported memory matches pandas deep memory usage in MiB.

    report = inspect_data(sample_df)
    metrics = report.set_index("Metric")["Value"]

    expected_memory = round(
        sample_df.memory_usage(deep=True).sum() / 1024**2, 4
    )

    assert metrics["memory_mb"] == pytest.approx(expected_memory)


def test_dataframe_unchanged(sample_df):
    # Verify that inspecting a DataFrame does not modify the original data.

    original_df = sample_df.copy(deep=True)

    inspect_data(sample_df)

    pd.testing.assert_frame_equal(sample_df, original_df)