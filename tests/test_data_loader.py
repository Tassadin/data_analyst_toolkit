import pytest
import pandas as pd

from analyst_toolkit import load_data


@pytest.fixture
def sample_csv(tmp_path):

    file_path = tmp_path / "sales.csv"

    file_path.write_text(
        "name;sales;city\n"
        "Marco;100;Napoli\n"
        "Anna;200;Roma\n"
        "Luca;300;Milano\n",
        encoding="utf-8"
    )

    return file_path


def test_load_csv(sample_csv):
    # Verify that a semicolon-separated CSV loads as a DataFrame with 3 rows and 3 columns.

    df = load_data(sample_csv, sep=";")

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (3, 3)


def test_nrows(sample_csv):
    # Verify that nrows limits the number of imported rows without removing columns.

    df = load_data(sample_csv, sep=";", nrows=2)

    assert df.shape == (2, 3)


def test_usecols(sample_csv):
    # Verify that usecols imports only the requested columns.

    df = load_data(
        sample_csv,
        sep=";",
        usecols=["name", "sales"]
    )

    assert list(df.columns) == ["name", "sales"]


def test_multiple_kwargs(sample_csv):
    # Verify that multiple CSV options work together and preserve the expected sales total.

    df = load_data(
        sample_csv,
        sep=";",
        encoding="utf-8",
        nrows=2,
        usecols=["name", "sales"]
    )

    assert df.shape == (2, 2)
    assert df["sales"].sum() == 300


def test_file_not_found(tmp_path):
    # Verify that requesting a missing file raises FileNotFoundError.

    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "missing.csv")


def test_unsupported_format(tmp_path):
    # Verify that an unsupported file extension raises ValueError.

    file_path = tmp_path / "test.txt"
    file_path.write_text("Test content")

    with pytest.raises(ValueError):
        load_data(file_path)


def test_invalid_parameter(sample_csv):
    # Verify that an unsupported reader argument raises TypeError.

    with pytest.raises(TypeError):
        load_data(sample_csv, invalid_parameter=True)


def test_uppercase_extension(tmp_path):
    # Verify that uppercase CSV extensions are recognized and numeric values are preserved.

    file_path = tmp_path / "sales.CSV"
    file_path.write_text("sales\n100\n200")

    df = load_data(file_path)

    assert df.shape == (2, 1)
    assert df["sales"].sum() == 300


def test_empty_file(tmp_path):
    # Verify that an empty CSV raises pandas EmptyDataError.

    file_path = tmp_path / "empty.csv"
    file_path.write_text("")

    with pytest.raises(pd.errors.EmptyDataError):
        load_data(file_path)


def test_load_excel(tmp_path):
    # Verify that an Excel round trip preserves the original DataFrame.

    file_path = tmp_path / "sales.xlsx"

    original_df = pd.DataFrame({
        "name": ["Marco", "Anna"],
        "sales": [100, 200]
    })

    original_df.to_excel(file_path, index=False)

    df = load_data(file_path)

    pd.testing.assert_frame_equal(df, original_df)


def test_excel_sheet_name(tmp_path):
    # Verify that sheet_name selects the requested Excel worksheet and its values.

    file_path = tmp_path / "report.xlsx"

    with pd.ExcelWriter(file_path) as writer:

        pd.DataFrame({
            "sales": [100, 200]
        }).to_excel(writer, sheet_name="Sales", index=False)

        pd.DataFrame({
            "costs": [50, 80]
        }).to_excel(writer, sheet_name="Costs", index=False)

    df = load_data(file_path, sheet_name="Costs")

    assert list(df.columns) == ["costs"]
    assert df["costs"].sum() == 130


def test_load_json(tmp_path):
    # Verify that a JSON records round trip preserves the original DataFrame.

    file_path = tmp_path / "sales.json"

    original_df = pd.DataFrame({
        "name": ["Marco", "Anna"],
        "sales": [100, 200]
    })

    original_df.to_json(file_path, orient="records")

    df = load_data(file_path, orient="records")

    pd.testing.assert_frame_equal(df, original_df)


def test_malformed_csv(tmp_path):
    # Verify that a CSV row with too many fields raises pandas ParserError.

    file_path = tmp_path / "malformed.csv"

    file_path.write_text(
        "name,sales\n"
        "Marco,100\n"
        "Anna,200,unexpected\n"
    )

    with pytest.raises(pd.errors.ParserError):
        load_data(file_path)