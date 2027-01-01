import pytest
import pandas as pd
import numpy as np

from analyst_toolkit import (
    validate_ranges,
    range_violations
)


# ==========================================
# VALIDATE_RANGES TESTS
# ==========================================


def test_validation_structure():
    # Verify that the function returns a DataFrame
    # with the expected number of rows and columns.

    df = pd.DataFrame({"Age": [20, 30, 40]})

    report = validate_ranges(df, {"Age": (18, 100)})

    assert isinstance(report, pd.DataFrame)
    assert report.shape == (1, 10)


def test_valid_values():
    # Verify that values within the allowed range
    # are correctly classified as valid.

    df = pd.DataFrame({"Age": [20, 30, 40]})

    report = validate_ranges(
        df, {"Age": (18, 100)}
    ).set_index("column")

    assert report.loc["Age", "valid_values"] == 3
    assert report.loc["Age", "invalid_values"] == 0


def test_out_of_range():
    # Verify that values outside the allowed range
    # are detected and their percentage is correct.

    df = pd.DataFrame({"Age": [-5, 25, 150]})

    report = validate_ranges(
        df, {"Age": (18, 100)}
    ).set_index("column")

    assert report.loc["Age", "out_of_range"] == 2

    assert report.loc["Age", "invalid_percentage"] == (
        pytest.approx(66.67)
    )


def test_inclusive_bounds():
    # Verify that the lower and upper boundaries
    # are included in the valid range.

    df = pd.DataFrame({"Score": [1, 3, 5]})

    report = validate_ranges(
        df, {"Score": (1, 5)}
    ).set_index("column")

    assert report.loc["Score", "valid_values"] == 3


def test_numeric_strings():
    # Verify that convertible numeric strings are valid
    # and non-convertible strings are reported as errors.

    df = pd.DataFrame({
        "Age": ["25", "40", "unknown"]
    })

    report = validate_ranges(
        df, {"Age": (18, 100)}
    ).set_index("column")

    assert report.loc["Age", "valid_values"] == 2
    assert report.loc["Age", "non_numeric"] == 1


def test_missing_values():
    # Verify that missing values are counted separately
    # and are not classified as invalid values.

    df = pd.DataFrame({
        "Age": [25, None, np.nan]
    })

    report = validate_ranges(
        df, {"Age": (18, 100)}
    ).set_index("column")

    assert report.loc["Age", "missing_values"] == 2
    assert report.loc["Age", "invalid_values"] == 0


def test_non_finite_values():
    # Verify that positive and negative infinity
    # are correctly classified as invalid.

    df = pd.DataFrame({
        "Age": [25, np.inf, -np.inf]
    })

    report = validate_ranges(
        df, {"Age": (18, 100)}
    ).set_index("column")

    assert report.loc["Age", "non_finite"] == 2
    assert report.loc["Age", "invalid_values"] == 2


def test_empty_dataframe():
    # Verify that empty datasets do not cause
    # division-by-zero errors.

    df = pd.DataFrame(columns=["Age"])

    report = validate_ranges(
        df, {"Age": (18, 100)}
    ).set_index("column")

    assert report.loc["Age", "valid_values"] == 0
    assert report.loc["Age", "invalid_percentage"] == 0


def test_invalid_rules():
    # Verify that nonexistent columns and reversed
    # numeric boundaries raise an appropriate exception.

    df = pd.DataFrame({"Age": [25, 30]})

    with pytest.raises(ValueError):
        validate_ranges(df, {"Salary": (0, 1000)})

    with pytest.raises(ValueError):
        validate_ranges(df, {"Age": (100, 18)})


def test_validation_dataframe_unchanged():
    # Verify that data validation does not modify
    # the original DataFrame.

    df = pd.DataFrame({
        "Age": [25, "40", "unknown", None]
    })

    original_df = df.copy(deep=True)

    validate_ranges(df, {"Age": (18, 100)})

    pd.testing.assert_frame_equal(original_df, df)


# ==========================================
# RANGE_VIOLATIONS TESTS
# ==========================================


def test_violations_structure():
    # Verify that the detailed report contains
    # all expected columns.

    df = pd.DataFrame({"Age": [25, -5]})

    report = range_violations(df, {"Age": (18, 100)})

    assert isinstance(report, pd.DataFrame)
    assert report.shape == (1, 7)

    assert list(report.columns) == [
        "column",
        "row_position",
        "index",
        "value",
        "lower_bound",
        "upper_bound",
        "reason"
    ]


def test_violation_reasons():
    # Verify that different errors are assigned
    # the correct reason.

    df = pd.DataFrame({
        "Age": [25, "unknown", np.inf, -5, 150]
    })

    report = range_violations(
        df, {"Age": (18, 100)}
    )

    counts = report["reason"].value_counts()

    assert counts["non_numeric"] == 1
    assert counts["non_finite"] == 1
    assert counts["out_of_range"] == 2


def test_violation_positions():
    # Verify that row positions and index labels
    # are correctly identified, even with duplicate indexes.

    df = pd.DataFrame(
        {"Age": [25, -5, 150]},
        index=[10, 20, 20]
    )

    report = range_violations(
        df, {"Age": (18, 100)}
    )

    assert list(report["row_position"]) == [1, 2]
    assert list(report["index"]) == [20, 20]
    assert list(report["value"]) == [-5, 150]


def test_include_missing():
    # Verify that missing values are included only
    # when explicitly requested by the analyst.

    df = pd.DataFrame({
        "Age": [25, None, "unknown"]
    })

    default_report = range_violations(
        df, {"Age": (18, 100)}
    )

    full_report = range_violations(
        df,
        {"Age": (18, 100)},
        include_missing=True
    )

    assert len(default_report) == 1
    assert len(full_report) == 2
    assert "missing" in full_report["reason"].values


def test_no_violations():
    # Verify that a fully valid dataset produces
    # an empty report with the expected structure.

    df = pd.DataFrame({"Age": [20, 30, 40]})

    report = range_violations(
        df, {"Age": (18, 100)}
    )

    assert report.empty
    assert report.shape == (0, 7)


def test_summary_detail_consistency():
    # Verify that the number of detailed violations
    # matches the invalid count in the summary report.

    df = pd.DataFrame({
        "Age": [25, -5, "unknown", None, np.inf, 150]
    })

    rules = {"Age": (18, 100)}

    summary = validate_ranges(df, rules)
    details = range_violations(df, rules)

    assert summary["invalid_values"].sum() == len(details)


def test_violations_dataframe_unchanged():
    # Verify that identifying violations does not alter the original dataset.

    df = pd.DataFrame({
        "Age": [25, -5, "unknown", None]
    })

    original_df = df.copy(deep=True)

    range_violations(df, {"Age": (18, 100)})

    pd.testing.assert_frame_equal(original_df, df)