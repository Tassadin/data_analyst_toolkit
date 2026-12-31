import pandas as pd
import numpy as np


def _classify_range(df, column, bounds):
    """
    Classify values against a numeric range.
    """

    if column not in df.columns:
        raise ValueError(f"Column not found: {column}")

    lower_bound, upper_bound = bounds

    if (
        not np.isfinite(lower_bound)
        or not np.isfinite(upper_bound)
        or lower_bound > upper_bound
    ):
        raise ValueError(f"Invalid bounds for: {column}")

    original = df[column]

    numeric = pd.to_numeric(
        original,
        errors="coerce"
    )

    missing = original.isna()

    non_numeric = (
        original.notna() & numeric.isna()
    )

    non_finite = (
        numeric.notna() & ~np.isfinite(numeric)
    )

    finite = (
        numeric.notna() & np.isfinite(numeric)
    )

    out_of_range = finite & (
        (numeric < lower_bound) |
        (numeric > upper_bound)
    )

    invalid = (
        non_numeric | non_finite | out_of_range
    )

    valid = finite & ~out_of_range

    return {
        "valid": valid,
        "missing": missing,
        "non_numeric": non_numeric,
        "non_finite": non_finite,
        "out_of_range": out_of_range,
        "invalid": invalid
    }


def validate_ranges(
    df: pd.DataFrame,
    rules: dict
) -> pd.DataFrame:
    """
    Validate numeric columns against predefined ranges.
    """

    results = []

    for column, bounds in rules.items():

        lower_bound, upper_bound = bounds

        masks = _classify_range(
            df, column, bounds
        )

        invalid_count = int(masks["invalid"].sum())

        results.append({
            "column": column,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "valid_values": int(masks["valid"].sum()),
            "missing_values": int(masks["missing"].sum()),
            "non_numeric": int(masks["non_numeric"].sum()),
            "non_finite": int(masks["non_finite"].sum()),
            "out_of_range": int(masks["out_of_range"].sum()),
            "invalid_values": invalid_count,
            "invalid_percentage": round(
                invalid_count / len(df) * 100, 2
            ) if len(df) > 0 else 0
        })

    return pd.DataFrame(
        results,
        columns=[
            "column",
            "lower_bound",
            "upper_bound",
            "valid_values",
            "missing_values",
            "non_numeric",
            "non_finite",
            "out_of_range",
            "invalid_values",
            "invalid_percentage"
        ]
    )


def range_violations(
    df: pd.DataFrame,
    rules: dict,
    include_missing=False
) -> pd.DataFrame:
    """
    Return detailed observations violating numeric ranges.
    """

    results = []

    reasons = [
        "non_numeric",
        "non_finite",
        "out_of_range"
    ]

    if include_missing:
        reasons.append("missing")

    for column, bounds in rules.items():

        lower_bound, upper_bound = bounds

        masks = _classify_range(
            df, column, bounds
        )

        for reason in reasons:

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
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "reason": reason
                })

    return pd.DataFrame(
        results,
        columns=[
            "column",
            "row_position",
            "index",
            "value",
            "lower_bound",
            "upper_bound",
            "reason"
        ]
    )