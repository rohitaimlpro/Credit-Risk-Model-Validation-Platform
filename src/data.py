"""Load, clean, and feature-engineer the UCI Default of Credit Card Clients dataset."""

from pathlib import Path

import pandas as pd

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "default_credit_card.xls"
PROCESSED_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "credit_data.csv"

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

RAW_FEATURE_COLS = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + PAY_COLS
    + BILL_COLS
    + PAY_AMT_COLS
)
ENGINEERED_FEATURE_COLS = [
    "UTILIZATION",
    "AVG_BILL_AMT",
    "AVG_PAY_AMT",
    "MAX_DELAY",
    "AVG_DELAY",
    "MONTHS_DELAYED",
    "REPAYMENT_RATIO",
]
FEATURE_COLS = RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS
TARGET_COL = "default"
ID_COL = "customer_id"


def load_raw() -> pd.DataFrame:
    return pd.read_excel(RAW_PATH, header=1)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"ID": ID_COL, "default payment next month": TARGET_COL})

    # Undocumented EDUCATION codes (0, 5, 6) and MARRIAGE code (0) bucketed into "other".
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["UTILIZATION"] = (df["BILL_AMT1"] / df["LIMIT_BAL"].replace(0, pd.NA)).fillna(0).clip(-5, 5)
    df["AVG_BILL_AMT"] = df[BILL_COLS].mean(axis=1)
    df["AVG_PAY_AMT"] = df[PAY_AMT_COLS].mean(axis=1)
    df["MAX_DELAY"] = df[PAY_COLS].max(axis=1)
    df["AVG_DELAY"] = df[PAY_COLS].mean(axis=1)
    df["MONTHS_DELAYED"] = (df[PAY_COLS] > 0).sum(axis=1)

    total_bill = df[BILL_COLS].sum(axis=1)
    total_pay = df[PAY_AMT_COLS].sum(axis=1)
    df["REPAYMENT_RATIO"] = (total_pay / total_bill.replace(0, pd.NA)).fillna(0).clip(-5, 5)

    return df


def build_dataset() -> pd.DataFrame:
    df = load_raw()
    df = clean(df)
    df = engineer_features(df)
    return df[[ID_COL] + FEATURE_COLS + [TARGET_COL]]


def load_processed() -> pd.DataFrame:
    if not PROCESSED_PATH.exists():
        raise FileNotFoundError(
            f"{PROCESSED_PATH} not found. Run `python run_pipeline.py` first."
        )
    return pd.read_csv(PROCESSED_PATH)


def run():
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Wrote {len(df)} rows x {df.shape[1]} cols -> {PROCESSED_PATH}")
    return df


if __name__ == "__main__":
    run()
