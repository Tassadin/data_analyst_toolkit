import pandas as pd
import numpy as np


def _classify_unique(df, columns):
    """
    Classify unique, duplicate and missing keys.
    """

    # Convert a single column name into a list.
    if isinstance(columns, str):
        columns = [columns]
    else:
        columns = list(columns)

    if not columns:
        raise ValueError("At least one column is required")

    if len(set(columns)) != len(columns):
        raise ValueError("Repeated column names")

    if not df.columns.is_unique:
        raise ValueError("DataFrame column names must be unique")

    # Verify that all requested columns exist.
    for column in columns:

        if column not in df.columns:
            raise ValueError(
                f"Column not found: {column}"
            )

    keys = df[columns]

    # Identify incomplete keys.
    missing = keys.isna().any(axis=1)

    # Identify all occurrences of duplicated keys.
    duplicates = (
        keys.duplicated(keep=False) & ~missing
    )

    # Count duplicated occurrences beyond the first.
    excess = (
        keys.duplicated(keep="first") & ~missing
    )

    # Identify complete keys that occur only once.
    unique = ~duplicates & ~missing

    return columns, {
        "missing": missing,
        "duplicates": duplicates,
        "excess": excess,
        "unique": unique
    }


def validate_unique(
    df: pd.DataFrame,
    columns
) -> pd.DataFrame:
    """
    Summarize the uniqueness of single or composite keys.
    """

    columns, masks = _classify_unique(df, columns)

    duplicate_count = int(
        masks["duplicates"].sum()
    )

    report = {
        "key_columns": tuple(columns),
        "total_rows": len(df),
        "unique_rows": int(masks["unique"].sum()),
        "duplicate_rows": duplicate_count,
        "excess_duplicates": int(masks["excess"].sum()),
        "missing_rows": int(masks["missing"].sum()),
        "duplicate_percentage": round(
            duplicate_count / len(df) * 100, 2
        ) if len(df) > 0 else 0
    }

    return pd.DataFrame([report])


def unique_violations(
    df: pd.DataFrame,
    columns,
    include_missing=False
) -> pd.DataFrame:
    """
    Return detailed duplicate and incomplete keys.
    """

    columns, masks = _classify_unique(df, columns)

    results = []

    reasons = ["duplicates"]

    if include_missing:
        reasons.append("missing")

    keys = df[columns]

    for reason in reasons:

        # Find the position of each affected row.
        positions = np.flatnonzero(
            masks[reason].to_numpy(
                dtype=bool,
                na_value=False
            )
        )

        for position in positions:

            results.append({
                "row_position": position,
                "index": df.index[position],
                "key_columns": tuple(columns),
                "key_values": tuple(
                    keys.iloc[position].tolist()
                ),
                "reason": (
                    "duplicate_key"
                    if reason == "duplicates"
                    else "missing_key"
                )
            })

    return pd.DataFrame(
        results,
        columns=[
            "row_position",
            "index",
            "key_columns",
            "key_values",
            "reason"
        ]
    )