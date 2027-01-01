import pytest
import pandas as pd

from analyst_toolkit import (
    validate_unique,
    unique_violations
)


# ==========================================
# VALIDATE_UNIQUE TESTS
# ==========================================


def test_unique_structure():
    # Verify that the function returns a DataFrame
    # with the expected structure and columns.

    df = pd.DataFrame({"ID": [1, 2, 3]})

    report = validate_unique(df, "ID")

    assert isinstance(report, pd.DataFrame)
    assert report.shape == (1, 7)

    assert list(report.columns) == [
        "key_columns",
        "total_rows",
        "unique_rows",
        "duplicate_rows",
        "excess_duplicates",
        "missing_rows",
        "duplicate_percentage"
    ]


def test_all_unique():
    # Verify that unique identifiers remain unique
    # even when combined with repeated timestamps.

    df = pd.DataFrame({
        "ID": [1, 2, 3, 4],
        "Timestamp": [
            "10:00:00",
            "10:00:00",
            "10:00:01",
            "10:00:01"
        ]
    })

    report = validate_unique(df, "ID").iloc[0]

    assert report["unique_rows"] == 4
    assert report["duplicate_rows"] == 0
    assert report["missing_rows"] == 0

    composite = validate_unique(
        df, ["ID", "Timestamp"]
    ).iloc[0]

    assert composite["unique_rows"] == 4
    assert composite["duplicate_rows"] == 0

    # Verify that timestamps alone are not unique.
    timestamps = validate_unique(
        df, "Timestamp"
    ).iloc[0]

    assert timestamps["duplicate_rows"] == 4


def test_duplicate_counts():
    # Verify the difference between all duplicate rows
    # and duplicate occurrences beyond the first.

    df = pd.DataFrame({
        "ID": [1, 2, 2, 2, 3]
    })

    report = validate_unique(df, "ID").iloc[0]

    assert report["unique_rows"] == 2
    assert report["duplicate_rows"] == 3
    assert report["excess_duplicates"] == 2
    assert report["duplicate_percentage"] == 60


def test_missing_keys():
    # Verify that incomplete composite keys are counted
    # separately and excluded from duplicate counts.

    df = pd.DataFrame({
        "Order_ID": [1, 2, 2],
        "Product_ID": ["A", None, None]
    })

    report = validate_unique(
        df, ["Order_ID", "Product_ID"]
    ).iloc[0]

    assert report["unique_rows"] == 1
    assert report["missing_rows"] == 2
    assert report["duplicate_rows"] == 0


def test_composite_key():
    # Verify that uniqueness is evaluated using
    # the combination of multiple columns.

    df = pd.DataFrame({
        "Order_ID": [101, 101, 102, 102],
        "Product_ID": ["A", "B", "A", "A"]
    })

    report = validate_unique(
        df, ["Order_ID", "Product_ID"]
    ).iloc[0]

    assert report["unique_rows"] == 2
    assert report["duplicate_rows"] == 2
    assert report["excess_duplicates"] == 1


def test_empty_dataframe():
    # Verify that an empty DataFrame does not
    # generate division-by-zero errors.

    df = pd.DataFrame(columns=["ID"])

    report = validate_unique(df, "ID").iloc[0]

    assert report["total_rows"] == 0
    assert report["duplicate_percentage"] == 0


def test_invalid_columns():
    # Verify that nonexistent columns and empty key
    # definitions raise appropriate exceptions.

    df = pd.DataFrame({"ID": [1, 2, 3]})

    with pytest.raises(ValueError):
        validate_unique(df, "Unknown")

    with pytest.raises(ValueError):
        validate_unique(df, [])


def test_repeated_key_columns():
    # Verify that the same column cannot be
    # specified twice in a composite key.

    df = pd.DataFrame({"ID": [1, 2, 3]})

    with pytest.raises(ValueError):
        validate_unique(df, ["ID", "ID"])


def test_duplicate_dataframe_columns():
    # Verify that ambiguous DataFrame column names
    # are rejected before validation.

    df = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=["ID", "ID"]
    )

    with pytest.raises(ValueError):
        validate_unique(df, "ID")


# ==========================================
# UNIQUE_VIOLATIONS TESTS
# ==========================================


def test_duplicate_positions():
    # Verify that all duplicate occurrences are reported
    # with their correct positions and index labels.

    df = pd.DataFrame(
        {"ID": [1, 2, 2, 3]},
        index=[10, 20, 20, 30]
    )

    report = unique_violations(df, "ID")

    assert len(report) == 2
    assert list(report["row_position"]) == [1, 2]
    assert list(report["index"]) == [20, 20]
    assert list(report["key_values"]) == [(2,), (2,)]


def test_include_missing():
    # Verify that incomplete keys appear in the report
    # only when explicitly requested.

    df = pd.DataFrame({
        "ID": [1, 2, 2, None]
    })

    default_report = unique_violations(df, "ID")

    full_report = unique_violations(
        df, "ID", include_missing=True
    )

    assert len(default_report) == 2
    assert len(full_report) == 3
    assert "missing_key" in full_report["reason"].values


def test_summary_detail_consistency():
    # Verify that the duplicate count in the summary
    # matches the number of detailed violations.

    df = pd.DataFrame({
        "ID": [1, 2, 2, 3, 3, 3]
    })

    summary = validate_unique(df, "ID").iloc[0]
    details = unique_violations(df, "ID")

    assert summary["duplicate_rows"] == len(details)


def test_original_dataframe_unchanged():
    # Verify that uniqueness validation does not
    # modify the original DataFrame.

    df = pd.DataFrame({
        "ID": [1, 2, 2, None]
    })

    original_df = df.copy(deep=True)

    validate_unique(df, "ID")
    unique_violations(df, "ID")

    pd.testing.assert_frame_equal(original_df, df)