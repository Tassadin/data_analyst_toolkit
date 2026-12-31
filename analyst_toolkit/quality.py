import pandas as pd
import numpy as np


def inspect_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a general overview of the dataset structure.
    """

    summary = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicate_rows": df.duplicated().sum(),
        "missing_values": df.isna().sum().sum(),
        "missing_percentage": round(
            df.isna().sum().sum() / df.size * 100, 2
        ) if df.size > 0 else 0,
        "memory_mb": round(
            df.memory_usage(deep=True).sum() / 1024**2, 4
        )
    }

    return pd.DataFrame(
        summary.items(),
        columns=["Metric", "Value"]
    )


def column_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a detailed data quality report for each column.
    """

    report = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "non_missing": df.notna().sum().values,
        "missing_values": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean() * 100
        ).round(2).fillna(0).values,
        "unique_values": df.nunique().values,
        "duplicate_values": (
            df.notna().sum() - df.nunique()
        ).values
    })

    return report


def detect_outliers(
    df: pd.DataFrame,
    columns=None,
    method="iqr",
    threshold=None
) -> pd.DataFrame:
    """
    Detect outliers using the IQR or Z-score method.
    """

    method = method.lower()

    if method not in ["iqr", "zscore"]:
        raise ValueError("Method must be 'iqr' or 'zscore'")

    if threshold is None:
        threshold = 1.5 if method == "iqr" else 3.0

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be positive and finite")

    numeric_columns = df.select_dtypes(
        include=["integer", "floating"]
    ).columns

    if columns is None:
        columns = list(numeric_columns)

    elif isinstance(columns, str):
        columns = [columns]

    results = []

    for column in columns:

        if column not in numeric_columns:
            raise ValueError(
                f"Column not found or not numeric: {column}"
            )

        series = df[column].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if series.empty:
            continue

        if method == "iqr":

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr

        else:

            mean = series.mean()
            std = series.std(ddof=0)

            if std == 0:
                continue

            lower_bound = mean - threshold * std
            upper_bound = mean + threshold * std

        outliers = series[
            (series < lower_bound) |
            (series > upper_bound)
        ]

        for index, value in outliers.items():

            results.append({
                "column": column,
                "index": index,
                "value": value,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "method": method
            })

    return pd.DataFrame(
        results,
        columns=[
            "column",
            "index",
            "value",
            "lower_bound",
            "upper_bound",
            "method"
        ]
    )


def outlier_summary(
    df: pd.DataFrame,
    columns=None,
    iqr_threshold=1.5,
    zscore_threshold=3.0
) -> pd.DataFrame:
    """
    Summarize and compare IQR and Z-score outliers
    for each selected numeric column.
    """

    if columns is None:

        columns = df.select_dtypes(
            include=["integer", "floating"]
        ).columns.tolist()

    elif isinstance(columns, str):

        columns = [columns]

    else:

        columns = list(columns)

    iqr_report = detect_outliers(
        df,
        columns=columns,
        method="iqr",
        threshold=iqr_threshold
    )

    zscore_report = detect_outliers(
        df,
        columns=columns,
        method="zscore",
        threshold=zscore_threshold
    )

    iqr_counts = iqr_report["column"].value_counts()
    zscore_counts = zscore_report["column"].value_counts()

    results = []

    for column in columns:

        valid_values = df[column].replace(
            [np.inf, -np.inf], np.nan
        ).count()

        iqr_count = iqr_counts.get(column, 0)
        zscore_count = zscore_counts.get(column, 0)

        results.append({
            "column": column,
            "valid_values": valid_values,
            "iqr_outliers": iqr_count,
            "iqr_percentage": round(
                iqr_count / valid_values * 100, 2
            ) if valid_values > 0 else 0,
            "zscore_outliers": zscore_count,
            "zscore_percentage": round(
                zscore_count / valid_values * 100, 2
            ) if valid_values > 0 else 0
        })

    report = pd.DataFrame(
        results,
        columns=[
            "column",
            "valid_values",
            "iqr_outliers",
            "iqr_percentage",
            "zscore_outliers",
            "zscore_percentage"
        ]
    )

    return report.sort_values(
        "iqr_percentage",
        ascending=False
    ).reset_index(drop=True)