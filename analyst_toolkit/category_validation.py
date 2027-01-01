import pandas as pd
import numpy as np


def _classify_categories(df, column, allowed_values):
    """
    Classify values against a set of allowed categories.
    """

    # Verify that the column exists.
    if column not in df.columns:
        raise ValueError(f"Column not found: {column}")

    # Prevent a single string from being interpreted
    # as a sequence of individual characters.
    if isinstance(allowed_values, str):
        raise ValueError(
            "Allowed values must be a collection"
        )

    allowed_values = list(allowed_values)

    if not allowed_values:
        raise ValueError(
            f"No allowed categories defined for: {column}"
        )

    series = df[column]

    # Identify missing, valid and invalid values.
    missing = series.isna()

    valid = series.notna() & series.isin(allowed_values)

    invalid = series.notna() & ~series.isin(allowed_values)

    return {
        "valid": valid,
        "missing": missing,
        "invalid": invalid
    }


def validate_categories(
    df: pd.DataFrame,
    rules: dict
) -> pd.DataFrame:
    """
    Summarize category validation results for each column.
    """

    results = []

    for column, allowed_values in rules.items():

        # Apply the shared classification logic.
        masks = _classify_categories(
            df, column, allowed_values
        )

        invalid_count = int(masks["invalid"].sum())

        results.append({
            "column": column,
            "valid_values": int(masks["valid"].sum()),
            "missing_values": int(masks["missing"].sum()),
            "invalid_values": invalid_count,
            "invalid_percentage": round(
                invalid_count / len(df) * 100, 2
            ) if len(df) > 0 else 0
        })

    return pd.DataFrame(
        results,
        columns=[
            "column",
            "valid_values",
            "missing_values",
            "invalid_values",
            "invalid_percentage"
        ]
    )


def category_violations(
    df: pd.DataFrame,
    rules: dict,
    include_missing=False
) -> pd.DataFrame:
    """
    Return detailed observations with invalid categories.
    """

    results = []

    reasons = ["invalid"]

    if include_missing:
        reasons.append("missing")

    for column, allowed_values in rules.items():

        # Apply the same rules used by the summary.
        masks = _classify_categories(
            df, column, allowed_values
        )

        for reason in reasons:

            # Identify the position of each violation.
            positions = np.flatnonzero(
                masks[reason].to_numpy(
                    dtype=bool,
                    na_value=False
                )
            )

            for position in positions:

                results.append({
                    "column": column,
                    "row_position": position,
                    "index": df.index[position],
                    "value": df[column].iloc[position],
                    "reason": (
                        "invalid_category"
                        if reason == "invalid"
                        else "missing"
                    )
                })

    return pd.DataFrame(
        results,
        columns=[
            "column",
            "row_position",
            "index",
            "value",
            "reason"
        ]
    )