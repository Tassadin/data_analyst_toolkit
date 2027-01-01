import pandas as pd
import numpy as np


def _get_required_columns(df, columns):
    """
    Validate the required column selection.
    """

    if isinstance(columns, str):
        columns = [columns]
    else:
        columns = list(columns)

    if not columns:
        raise ValueError("At least one column is required")

    if len(set(columns)) != len(columns):
        raise ValueError("Repeated column names")

    if not df.columns.is_unique:
        raise ValueError(
            "DataFrame column names must be unique"
        )

    for column in columns:

        if column not in df.columns:
            raise ValueError(
                f"Column not found: {column}"
            )

    return columns


def _normalize_tokens(missing_tokens):
    """
    Normalize user-defined missing value placeholders.
    """

    if missing_tokens is None:
        return set()

    if isinstance(missing_tokens, str):
        missing_tokens = [missing_tokens]

    tokens = set()

    for token in missing_tokens:

        if not isinstance(token, str):
            raise ValueError("Missing tokens must be strings")

        if not token.strip():
            raise ValueError("Missing tokens cannot be blank")

        tokens.add(token.strip().casefold())

    return tokens


def _classify_required(
    series,
    include_blank,
    missing_tokens
):
    """
    Identify missing values, blank strings
    and textual placeholders.
    """

    tokens = _normalize_tokens(missing_tokens)

    # Identify actual missing values.
    missing = series.isna()

    # Identify empty or whitespace-only strings.
    blank = series.astype(object).map(
        lambda value: (
            isinstance(value, str)
            and not value.strip()
        )
    ).astype(bool)

    # Identify user-defined textual placeholders.
    text_missing = series.astype(object).map(
        lambda value: (
            isinstance(value, str)
            and value.strip().casefold() in tokens
        )
    ).astype(bool)

    # Actual missing values and placeholders are invalid.
    invalid = missing | text_missing

    # Include blank strings if requested.
    if include_blank:
        invalid = invalid | blank

    valid = ~invalid

    return {
        "missing": missing,
        "blank": blank,
        "text_missing": text_missing,
        "invalid": invalid,
        "valid": valid
    }


def validate_required(
    df: pd.DataFrame,
    columns,
    include_blank=True,
    missing_tokens=None
) -> pd.DataFrame:
    """
    Summarize missing and incomplete required fields.
    """

    columns = _get_required_columns(df, columns)

    missing_tokens = _normalize_tokens(missing_tokens)

    results = []

    for column in columns:

        masks = _classify_required(
            df[column],
            include_blank,
            missing_tokens
        )

        invalid_count = int(masks["invalid"].sum())

        results.append({
            "column": column,
            "total_rows": len(df),
            "valid_values": int(masks["valid"].sum()),
            "missing_values": int(masks["missing"].sum()),
            "blank_values": int(masks["blank"].sum()),
            "text_missing_values": int(
                masks["text_missing"].sum()
            ),
            "invalid_values": invalid_count,
            "invalid_percentage": round(
                invalid_count / len(df) * 100, 2
            ) if len(df) > 0 else 0
        })

    return pd.DataFrame(
        results,
        columns=[
            "column",
            "total_rows",
            "valid_values",
            "missing_values",
            "blank_values",
            "text_missing_values",
            "invalid_values",
            "invalid_percentage"
        ]
    )


def required_violations(
    df: pd.DataFrame,
    columns,
    include_blank=True,
    missing_tokens=None
) -> pd.DataFrame:
    """
    Return detailed violations of required fields.
    """

    columns = _get_required_columns(df, columns)

    missing_tokens = _normalize_tokens(missing_tokens)

    results = []

    reasons = ["missing", "text_missing"]

    if include_blank:
        reasons.append("blank")

    reason_labels = {
        "missing": "missing_value",
        "blank": "blank_value",
        "text_missing": "text_missing_value"
    }

    for column in columns:

        masks = _classify_required(
            df[column],
            include_blank,
            missing_tokens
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
                    "reason": reason_labels[reason]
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