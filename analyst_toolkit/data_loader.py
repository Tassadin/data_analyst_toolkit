from pathlib import Path
import pandas as pd


def load_data(file_path, **kwargs):
    """
    Load a CSV, Excel or JSON file into a pandas DataFrame.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    if extension == ".csv":
        return pd.read_csv(path, **kwargs)

    elif extension in [".xlsx", ".xls"]:
        return pd.read_excel(path, **kwargs)

    elif extension == ".json":
        return pd.read_json(path, **kwargs)

    else:
        raise ValueError(f"Unsupported file format: {extension}")
