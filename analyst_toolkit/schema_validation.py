import pandas as pd
from pandas.api import types


# Check whether a column matches the expected data type.
def _matches_dtype(series, expected_dtype):

    dtype = series.dtype

    if expected_dtype == "integer":
        return types.is_integer_dtype(dtype)

    if expected_dtype == "float":
        return types.is_float_dtype(dtype)

    if expected_dtype == "numeric":
        return (
            types.is_integer_dtype(dtype)
            or types.is_float_dtype(dtype)
        )

    if expected_dtype == "string":

        if types.is_object_dtype(dtype):
            return all(
                isinstance(value, str)
                for value in series.dropna()
            )

        return types.is_string_dtype(dtype)

    if expected_dtype == "boolean":
        return types.is_bool_dtype(dtype)

    if expected_dtype == "datetime":
        return types.is_datetime64_any_dtype(dtype)

    if expected_dtype == "category":
        return isinstance(dtype, pd.CategoricalDtype)

    return False


# Compare the actual dataset structure with an expected schema.
def validate_schema(
    df: pd.DataFrame,
    schema: dict,
    strict: bool = False
) -> pd.DataFrame:

    supported_types = {
        "integer",
        "float",
        "numeric",
        "string",
        "boolean",
        "datetime",
        "category"
    }

    # Validate the schema configuration.
    if not isinstance(schema, dict) or not schema:
        raise ValueError("Schema must be a non-empty dictionary")

    if not df.columns.is_unique:
        raise ValueError("DataFrame column names must be unique")

    results = []

    for column, expected_dtype in schema.items():

        # Reject unsupported data types.
        if expected_dtype not in supported_types:
            raise ValueError(
                f"Unsupported data type: {expected_dtype}"
            )

        # Identify missing columns.
        if column not in df.columns:

            results.append({
                "column": column,
                "expected_dtype": expected_dtype,
                "actual_dtype": None,
                "status": "missing_column",
                "valid": False
            })

            continue

        # Compare actual and expected data types.
        actual_dtype = str(df[column].dtype)

        valid = _matches_dtype(
            df[column],
            expected_dtype
        )

        results.append({
            "column": column,
            "expected_dtype": expected_dtype,
            "actual_dtype": actual_dtype,
            "status": "valid" if valid else "dtype_mismatch",
            "valid": valid
        })

    # Identify unexpected columns in strict mode.
    if strict:

        for column in df.columns:

            if column not in schema:

                results.append({
                    "column": column,
                    "expected_dtype": None,
                    "actual_dtype": str(df[column].dtype),
                    "status": "unexpected_column",
                    "valid": False
                })

    return pd.DataFrame(results)