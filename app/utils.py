import pandas as pd


def load_data():
    try:
        df = pd.read_csv("corporate_users.csv")
        df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
        df["department"] = df["department"].str.strip()
        df["name"] = df["name"].str.strip()
        return df
    except Exception as e:
        raise RuntimeError(f"Error loading data: {e}")
