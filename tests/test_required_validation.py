import pandas as pd
import pytest

from analyst_toolkit import (
    validate_required,
    required_violations
)


# Test 1: Verify that the report contains all expected columns.
def test_required_report_structure():

    df = pd.DataFrame({"Age": [20, 25, 30]})

    report = validate_required(df, columns="Age")

    assert list(report.columns) == [
        "column",
        "total_rows",
        "valid_values",
        "missing_values",
        "blank_values",
        "text_missing_values",
        "invalid_values",
        "invalid_percentage"
    ]


# Test 2: Verify that actual missing values, blank values
# and textual placeholders are classified separately.
def test_required_value_classification():

    df = pd.DataFrame({
        "Age": [20, None, "", "   ", "NaN", "NULL"]
    })

    report = validate_required(
        df,
        columns="Age",
        missing_tokens=["nan", "null"]
    )

    row = report.iloc[0]

    assert row["total_rows"] == 6
    assert row["valid_values"] == 1
    assert row["missing_values"] == 1
    assert row["blank_values"] == 2
    assert row["text_missing_values"] == 2
    assert row["invalid_values"] == 5
    assert row["invalid_percentage"] == 83.33


# Test 3: Verify that textual placeholders are detected
# regardless of capitalization and surrounding whitespace.
def test_missing_token_normalization():

    df = pd.DataFrame({
        "Age": [" NaN ", "NAN", "nan", "nAn"]
    })

    report = validate_required(
        df,
        columns="Age",
        missing_tokens=["nan"]
    )

    assert report.iloc[0]["text_missing_values"] == 4
    assert report.iloc[0]["invalid_values"] == 4


# Test 4: Verify that only exact textual placeholders
# are classified as missing, avoiding false positives.
def test_missing_token_exact_match():

    df = pd.DataFrame({
        "Age": ["N/A", "N/A123", "test", "banana"]
    })

    report = validate_required(
        df,
        columns="Age",
        missing_tokens=["n/a", "nan"]
    )

    assert report.iloc[0]["text_missing_values"] == 1
    assert report.iloc[0]["valid_values"] == 3


# Test 5: Verify that textual placeholders are not
# automatically classified as missing without explicit rules.
def test_default_missing_tokens():

    df = pd.DataFrame({
        "Age": ["NaN", "NULL", "N/A", "unknown"]
    })

    report = validate_required(df, columns="Age")

    assert report.iloc[0]["text_missing_values"] == 0
    assert report.iloc[0]["valid_values"] == 4


# Test 6: Verify that blank values are still counted
# but are not considered invalid when include_blank is False.
def test_exclude_blank_values():

    df = pd.DataFrame({
        "Age": ["", "   ", None, "NULL", "25"]
    })

    report = validate_required(
        df,
        columns="Age",
        include_blank=False,
        missing_tokens=["null"]
    )

    row = report.iloc[0]

    assert row["blank_values"] == 2
    assert row["missing_values"] == 1
    assert row["text_missing_values"] == 1
    assert row["invalid_values"] == 2
    assert row["valid_values"] == 3
    assert row["invalid_percentage"] == 40.0


# Test 7: Verify that zero and False are valid
# present values and are not classified as missing.
def test_zero_and_false_values():

    df = pd.DataFrame({
        "Value": [0, False, 0.0]
    })

    report = validate_required(df, columns="Value")

    assert report.iloc[0]["valid_values"] == 3
    assert report.iloc[0]["invalid_values"] == 0


# Test 8: Verify that an empty DataFrame is handled
# correctly without division by zero.
def test_required_empty_dataframe():

    df = pd.DataFrame(columns=["Age"])

    report = validate_required(df, columns="Age")

    assert report.iloc[0]["total_rows"] == 0
    assert report.iloc[0]["valid_values"] == 0
    assert report.iloc[0]["invalid_values"] == 0
    assert report.iloc[0]["invalid_percentage"] == 0


# Test 9: Verify that multiple required columns
# are validated independently.
def test_multiple_required_columns():

    df = pd.DataFrame({
        "Age": [20, None, 30],
        "Name": ["Marco", "", None]
    })

    report = validate_required(
        df,
        columns=["Age", "Name"]
    ).set_index("column")

    assert report.loc["Age", "invalid_values"] == 1
    assert report.loc["Name", "invalid_values"] == 2


# Test 10: Verify that invalid column selections
# raise an appropriate exception.
def test_invalid_required_columns():

    df = pd.DataFrame({"Age": [20, 30]})

    with pytest.raises(ValueError):
        validate_required(df, columns="Unknown")

    with pytest.raises(ValueError):
        validate_required(df, columns=[])

    with pytest.raises(ValueError):
        validate_required(df, columns=["Age", "Age"])


# Test 11: Verify that invalid textual placeholder
# definitions raise an appropriate exception.
def test_invalid_missing_tokens():

    df = pd.DataFrame({"Age": [20, 30]})

    with pytest.raises(ValueError):
        validate_required(
            df,
            columns="Age",
            missing_tokens=[123]
        )

    with pytest.raises(ValueError):
        validate_required(
            df,
            columns="Age",
            missing_tokens=["   "]
        )


# Test 12: Verify that violation details correctly identify
# row positions, original indexes and violation reasons,
# even when DataFrame indexes are duplicated.
def test_required_violation_details():

    df = pd.DataFrame(
        {"Age": [20, None, "", "NULL"]},
        index=[10, 10, 20, 20]
    )

    violations = required_violations(
        df,
        columns="Age",
        missing_tokens=["null"]
    )

    violations = violations.sort_values("row_position")

    assert violations["row_position"].tolist() == [1, 2, 3]
    assert violations["index"].tolist() == [10, 20, 20]

    assert violations["reason"].tolist() == [
        "missing_value",
        "blank_value",
        "text_missing_value"
    ]


# Test 13: Verify that the total number of reported
# violations matches the invalid values in the summary.
def test_required_report_consistency():

    df = pd.DataFrame({
        "Age": [20, None, "", "NaN"],
        "Name": ["Marco", "", "Anna", None]
    })

    report = validate_required(
        df,
        columns=["Age", "Name"],
        missing_tokens=["nan"]
    )

    violations = required_violations(
        df,
        columns=["Age", "Name"],
        missing_tokens=["nan"]
    )

    assert report["invalid_values"].sum() == len(violations)


# Test 14: Verify that validation does not modify
# the original DataFrame.
def test_required_dataframe_immutability():

    df = pd.DataFrame({
        "Age": [20, None, "", " NaN "]
    })

    original_df = df.copy(deep=True)

    validate_required(
        df,
        columns="Age",
        missing_tokens=["nan"]
    )

    required_violations(
        df,
        columns="Age",
        missing_tokens=["nan"]
    )

    pd.testing.assert_frame_equal(df, original_df)