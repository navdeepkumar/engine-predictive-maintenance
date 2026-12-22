"""Data registration: validate the engine dataset stored in the repository and print a summary.

Run from the repository root:  python engine_project/model_building/data_register.py
Exits with a non-zero status if a check fails, which stops the GitHub Actions pipeline.
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd

DATA_PATH = os.path.join("engine_project", "data", "engine_data.csv")
REGISTRY_PATH = os.path.join("engine_project", "data", "registration.json")
TARGET = "Engine Condition"
MIN_ROWS = 1000

# Every column the downstream scripts rely on (six sensors + target)
EXPECTED_COLUMNS = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure", "Coolant pressure",
    "lub oil temp", "Coolant temp", "Engine Condition",
]


def file_md5(path):
    """MD5 fingerprint of the file, used as the dataset version."""
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def main():
    print("=" * 60)
    print("DATA REGISTRATION")
    print("=" * 60)

    # 1. The dataset must exist in the repository data folder
    if not os.path.exists(DATA_PATH):
        sys.exit(f"[FAIL] Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"[OK]   Loaded {DATA_PATH}")

    # 2. All expected columns must be present
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"[FAIL] Missing expected columns: {missing}")
    print(f"[OK]   All {len(EXPECTED_COLUMNS)} expected columns present")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        print(f"[INFO] Extra columns found (removed later by prep.py): {extra}")

    # 3. Every expected column must be numeric (sensor readings and a 0/1 label)
    non_numeric = [c for c in EXPECTED_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        sys.exit(f"[FAIL] Non-numeric columns: {non_numeric}")
    print("[OK]   All expected columns are numeric")

    # 4. Target must be binary 0/1
    if not set(df[TARGET].dropna().unique()) <= {0, 1}:
        sys.exit(f"[FAIL] {TARGET} must only contain 0/1")
    print(f"[OK]   Target '{TARGET}' is binary (0 = Normal, 1 = Faulty)")

    # 5. Enough rows to train on
    if len(df) < MIN_ROWS:
        sys.exit(f"[FAIL] Only {len(df)} rows, need at least {MIN_ROWS}")
    print(f"[OK]   Row count {len(df):,} >= {MIN_ROWS:,}")

    # 6. Physical sanity check: speeds, pressures and temperatures cannot be negative
    sensors = [c for c in EXPECTED_COLUMNS if c != TARGET]
    negatives = {c: int((df[c] < 0).sum()) for c in sensors if (df[c] < 0).any()}
    if negatives:
        sys.exit(f"[FAIL] Negative sensor readings found: {negatives}")
    print("[OK]   No negative sensor readings")

    # 7. Summary
    version = file_md5(DATA_PATH)
    rate = df[TARGET].value_counts(normalize=True).sort_index()
    print("\n--- Dataset summary ---")
    print(f"Version (MD5)   : {version}")
    print(f"Rows x columns  : {df.shape[0]:,} x {df.shape[1]}")
    print(f"Missing values  : {int(df.isnull().sum().sum())}")
    print(f"Duplicate rows  : {int(df.duplicated().sum())}")
    print(f"Target balance  : Normal (0) = {rate.get(0, 0):.1%} | Faulty (1) = {rate.get(1, 0):.1%}")
    print("\nSensor ranges:")
    print(df[sensors].describe().T[["mean", "min", "max"]].round(2).to_string())

    # 8. Write a small registration record so every pipeline run knows which data version it used
    record = {
        "dataset": DATA_PATH,
        "version_md5": version,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": int(df.shape[0]),
        "columns": list(df.columns),
        "target_balance": {str(k): round(float(v), 4) for k, v in rate.items()},
    }
    with open(REGISTRY_PATH, "w") as f:
        json.dump(record, f, indent=2)
    print(f"\nRegistration record written to {REGISTRY_PATH}")
    print("Dataset registered successfully.")


if __name__ == "__main__":
    main()
