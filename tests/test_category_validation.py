import pytest
import pandas as pd

from analyst_toolkit import (
    validate_categories,
    category_violations
)


# ==========================================
# VALIDATE_CATEGORIES TESTS
# ==========================================


def test_category_structure():
    # Verify that the summary returns a DataFrame
    # with the expected columns.

    df = pd.DataFrame({"Mode": ["Online", "Offline"]})

    report = validate_categories(
        df, {"Mode": ["Online", "Offline"]}
    )

    assert isinstance(report, pd.DataFrame)
    assert report.shape == (1, 5)

    assert list(report.columns) == [
        "column",
        "valid_values",
        "missing_values",
        "invalid_values",
        "invalid_percentage"
    ]


def test_category_counts():
    # Verify that valid, invalid and missing
    # values are counted correctly.

    df = pd.DataFrame({
        "Mode": [
            "Online", "Offline",
            "Other", None
        ]
    })

    report = validate_categories(
        df, {"Mode": ["Online", "Offline"]}
    ).set_index("column")

    assert report.loc["Mode", "valid_values"] == 2
    assert report.loc["Mode", "invalid_values"] == 1
    assert report.loc["Mode", "missing_values"] == 1
    assert report.loc["Mode", "invalid_percentage"] == 25


def test_case_sensitivity():
    # Verify that categories are case-sensitive
    # and are not automatically normalized.

    df = pd.DataFrame({
        "Mode": ["Online", "online", "ONLINE"]
    })

    report = validate_categories(
        df, {"Mode": ["Online"]}
    ).set_index("column")

    assert report.loc["Mode", "valid_values"] == 1
    assert report.loc["Mode", "invalid_values"] == 2


def test_discrete_numeric_categories():
    # Verify that numeric categories must belong
    # to the allowed set, not just a numeric range.

    df = pd.DataFrame({
        "Score": [1, 2, 2.5, 5, 6]
    })

    report = validate_categories(
        df, {"Score": [1, 2, 3, 4, 5]}
    ).set_index("column")

    assert report.loc["Score", "valid_values"] == 3
    assert report.loc["Score", "invalid_values"] == 2


def test_missing_categories():
    # Verify that missing values are counted
    # separately from invalid categories.

    df = pd.DataFrame({
        "Mode": ["Online", None, None]
    })

    report = validate_categories(
        df, {"Mode": ["Online"]}
    ).set_index("column")

    assert report.loc["Mode", "missing_values"] == 2
    assert report.loc["Mode", "invalid_values"] == 0


def test_empty_dataframe():
    # Verify that an empty DataFrame does not
    # produce a division-by-zero error.

    df = pd.DataFrame(columns=["Mode"])

    report = validate_categories(
        df, {"Mode": ["Online"]}
    ).set_index("column")

    assert report.loc["Mode", "valid_values"] == 0
    assert report.loc["Mode", "invalid_percentage"] == 0


def test_missing_column():
    # Verify that an invalid column name
    # raises an appropriate exception.

    df = pd.DataFrame({"Mode": ["Online"]})

    with pytest.raises(ValueError):
        validate_categories(
            df, {"Unknown": ["Online"]}
        )


def test_invalid_category_rules():
    # Verify that empty category lists and single
    # strings are rejected as invalid rules.

    df = pd.DataFrame({"Mode": ["Online"]})

    with pytest.raises(ValueError):
        validate_categories(df, {"Mode": []})

    with pytest.raises(ValueError):
        validate_categories(df, {"Mode": "Online"})


# ==========================================
# CATEGORY_VIOLATIONS TESTS
# ==========================================


def test_category_violation_positions():
    # Verify that invalid categories are reported
    # with the correct values and row positions.

    df = pd.DataFrame(
        {"Mode": ["Online", "Other", "Test"]},
        index=[10, 20, 20]
    )

    report = category_violations(
        df, {"Mode": ["Online"]}
    )

    assert report.shape == (2, 5)

    assert list(report.columns) == [
        "column",
        "row_position",
        "index",
        "value",
        "reason"
    ]

    assert list(report["row_position"]) == [1, 2]
    assert list(report["index"]) == [20, 20]
    assert list(report["value"]) == ["Other", "Test"]

    assert all(
        report["reason"] == "invalid_category"
    )


def test_include_missing():
    # Verify that missing values appear in the detailed
    # report only when explicitly requested.

    df = pd.DataFrame({
        "Mode": ["Online", "Other", None]
    })

    rules = {"Mode": ["Online"]}

    default_report = category_violations(df, rules)

    full_report = category_violations(
        df, rules, include_missing=True
    )

    assert len(default_report) == 1
    assert len(full_report) == 2
    assert "missing" in full_report["reason"].values


def test_summary_detail_consistency():
    # Verify that summary counts match the detailed
    # number of category violations.

    df = pd.DataFrame({
        "Mode": [
            "Online", "Offline",
            "Other", "Test", None
        ]
    })

    rules = {"Mode": ["Online", "Offline"]}

    summary = validate_categories(df, rules)
    details = category_violations(df, rules)

    assert summary["invalid_values"].sum() == len(details)


def test_original_dataframe_unchanged():
    # Verify that neither validation function
    # modifies the original DataFrame.

    df = pd.DataFrame({
        "Mode": ["Online", "Other", None]
    })

    original_df = df.copy(deep=True)

    rules = {"Mode": ["Online"]}

    validate_categories(df, rules)
    category_violations(df, rules)

    pd.testing.assert_frame_equal(original_df, df)