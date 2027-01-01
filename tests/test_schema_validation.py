import pandas as pd
import pytest

from analyst_toolkit import validate_schema


# Test 1: Verify that the schema validation report
# contains all expected columns.
def test_schema_report_structure():

    df = pd.DataFrame({"Age": [20, 25, 30]})

    report = validate_schema(df, {"Age": "integer"})

    assert list(report.columns) == [
        "column",
        "expected_dtype",
        "actual_dtype",
        "status",
        "valid"
    ]


# Test 2: Verify that all seven supported data types
# are correctly recognized.
def test_supported_data_types():

    df = pd.DataFrame({
        "Integer": [1, 2],
        "Float": [1.5, 2.5],
        "Numeric": [10, 20],
        "String": ["Marco", "Anna"],
        "Boolean": [True, False],
        "Datetime": pd.to_datetime([
            "2027-01-01",
            "2027-01-02"
        ]),
        "Category": pd.Categorical(["A", "B"])
    })

    schema = {
        "Integer": "integer",
        "Float": "float",
        "Numeric": "numeric",
        "String": "string",
        "Boolean": "boolean",
        "Datetime": "datetime",
        "Category": "category"
    }

    report = validate_schema(df, schema)

    assert len(report) == 7
    assert report["valid"].all()


# Test 3: Verify that numeric values stored as strings
# are correctly identified as a data type mismatch.
def test_dtype_mismatch():

    df = pd.DataFrame({"Age": ["20", "25", "30"]})

    report = validate_schema(df, {"Age": "integer"})

    assert report.iloc[0]["status"] == "dtype_mismatch"
    assert not report.iloc[0]["valid"]


# Test 4: Verify that an expected column that is absent
# from the DataFrame is reported as missing.
def test_missing_column():

    df = pd.DataFrame({"Age": [20, 30]})

    report = validate_schema(
        df,
        {
            "Age": "integer",
            "Customer_ID": "integer"
        }
    ).set_index("column")

    assert report.loc["Customer_ID", "status"] == "missing_column"
    assert not report.loc["Customer_ID", "valid"]


# Test 5: Verify that unexpected columns are ignored
# when strict mode is disabled.
def test_non_strict_mode():

    df = pd.DataFrame({
        "Age": [20, 30],
        "Gender": ["M", "F"]
    })

    report = validate_schema(
        df,
        {"Age": "integer"},
        strict=False
    )

    assert len(report) == 1
    assert report["valid"].all()


# Test 6: Verify that unexpected columns are reported
# when strict mode is enabled.
def test_strict_mode():

    df = pd.DataFrame({
        "Age": [20, 30],
        "Gender": ["M", "F"]
    })

    report = validate_schema(
        df,
        {"Age": "integer"},
        strict=True
    ).set_index("column")

    assert report.loc["Gender", "status"] == "unexpected_column"
    assert not report.loc["Gender", "valid"]


# Test 7: Verify that nullable pandas data types
# are recognized even when missing values are present.
def test_nullable_data_types():

    df = pd.DataFrame({
        "Age": pd.Series([20, pd.NA], dtype="Int64"),
        "Salary": pd.Series([1500.5, pd.NA], dtype="Float64"),
        "Active": pd.Series([True, pd.NA], dtype="boolean"),
        "Name": pd.Series(["Marco", pd.NA], dtype="string")
    })

    schema = {
        "Age": "integer",
        "Salary": "numeric",
        "Active": "boolean",
        "Name": "string"
    }

    report = validate_schema(df, schema)

    assert report["valid"].all()


# Test 8: Verify that object columns containing only
# strings and missing values are accepted as textual columns.
def test_object_string_column():

    df = pd.DataFrame({
        "Name": pd.Series(
            ["Marco", "Anna", None],
            dtype="object"
        )
    })

    report = validate_schema(df, {"Name": "string"})

    assert report.iloc[0]["valid"]


# Test 9: Verify that object columns containing mixed
# numeric and textual values are not accepted as strings.
def test_mixed_object_column():

    df = pd.DataFrame({
        "Value": pd.Series(
            ["Marco", 100, True],
            dtype="object"
        )
    })

    report = validate_schema(df, {"Value": "string"})

    assert report.iloc[0]["status"] == "dtype_mismatch"
    assert not report.iloc[0]["valid"]


# Test 10: Verify that boolean values are not incorrectly
# classified as integer or numeric data types.
def test_boolean_is_not_numeric():

    df = pd.DataFrame({"Active": [True, False]})

    integer_report = validate_schema(
        df,
        {"Active": "integer"}
    )

    numeric_report = validate_schema(
        df,
        {"Active": "numeric"}
    )

    assert not integer_report.iloc[0]["valid"]
    assert not numeric_report.iloc[0]["valid"]


# Test 11: Verify that an empty DataFrame with explicitly
# defined data types can still be validated.
def test_empty_dataframe_with_dtypes():

    df = pd.DataFrame({
        "Age": pd.Series(dtype="int64"),
        "Name": pd.Series(dtype="string")
    })

    report = validate_schema(
        df,
        {
            "Age": "integer",
            "Name": "string"
        }
    )

    assert df.empty
    assert report["valid"].all()


# Test 12: Verify that an invalid or empty schema
# raises an appropriate exception.
def test_invalid_schema():

    df = pd.DataFrame({"Age": [20, 30]})

    with pytest.raises(ValueError):
        validate_schema(df, {})

    with pytest.raises(ValueError):
        validate_schema(df, ["Age"])

    with pytest.raises(ValueError):
        validate_schema(df, None)


# Test 13: Verify that unsupported expected data types
# raise an appropriate exception.
def test_unsupported_dtype():

    df = pd.DataFrame({"Age": [20, 30]})

    with pytest.raises(ValueError):
        validate_schema(df, {"Age": "unsupported_type"})


# Test 14: Verify that duplicate DataFrame column names
# are rejected to prevent ambiguous validation.
def test_duplicate_column_names():

    df = pd.DataFrame(
        [[20, 30]],
        columns=["Age", "Age"]
    )

    with pytest.raises(ValueError):
        validate_schema(df, {"Age": "integer"})


# Test 15: Verify that schema validation does not modify
# the values or data types of the original DataFrame.
def test_schema_dataframe_immutability():

    df = pd.DataFrame({
        "Age": ["20", "30"],
        "Active": [True, False]
    })

    original_df = df.copy(deep=True)

    validate_schema(
        df,
        {
            "Age": "integer",
            "Active": "boolean"
        }
    )

    pd.testing.assert_frame_equal(df, original_df)