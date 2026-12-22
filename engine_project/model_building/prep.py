"""Data preparation: clean the registered dataset and create stratified train/test splits.

Run from the repository root:  python engine_project/model_building/prep.py
Writes Xtrain.csv, Xtest.csv, ytrain.csv and ytest.csv to engine_project/data/processed/.
The GitHub Actions workflow uploads that folder as the "data-splits" artifact for the next job.
"""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("engine_project", "data", "engine_data.csv")
OUTPUT_DIR = os.path.join("engine_project", "data", "processed")
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Readable snake_case names for the six sensors and the target
RENAME = {
    "Engine rpm": "engine_rpm",
    "Lub oil pressure": "lub_oil_pressure",
    "Fuel pressure": "fuel_pressure",
    "Coolant pressure": "coolant_pressure",
    "lub oil temp": "lub_oil_temp",
    "Coolant temp": "coolant_temp",
    "Engine Condition": "engine_condition",
}
TARGET = "engine_condition"
FEATURES = [c for c in RENAME.values() if c != TARGET]

# 1. Load the dataset directly from the repository data folder
df = pd.read_csv(DATA_PATH)
print(f"Loaded {DATA_PATH}: {df.shape[0]:,} rows x {df.shape[1]} columns")

# 2. Standardise column names
df = df.rename(columns=RENAME)

# 3. Remove unnecessary columns: keep only the six sensors and the target
unnecessary = [c for c in df.columns if c not in FEATURES + [TARGET]]
df = df.drop(columns=unnecessary)
print(f"Removed unnecessary columns: {unnecessary if unnecessary else 'none found'}")

# 4. Drop rows without a label, then exact duplicates
n_before = len(df)
df = df.dropna(subset=[TARGET])
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {n_before - len(df)} unlabelled or duplicate rows")

# 5. Impute missing sensor readings with the median (none today, future data may have gaps)
n_missing = int(df[FEATURES].isnull().sum().sum())
df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
print(f"Imputed {n_missing} missing sensor values with the median")

# 6. Outliers are kept on purpose: the EDA showed their faulty rate differs from the rest
#    (they carry fault signal), and tree-based models are not distorted by extreme values
df[TARGET] = df[TARGET].astype(int)

# 7. Stratified train/test split (keeps the class balance identical in both sets)
X, y = df[FEATURES], df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

# 8. Save the splits locally; the workflow passes this folder to the next job as an artifact
os.makedirs(OUTPUT_DIR, exist_ok=True)
Xtrain.to_csv(os.path.join(OUTPUT_DIR, "Xtrain.csv"), index=False)
Xtest.to_csv(os.path.join(OUTPUT_DIR, "Xtest.csv"), index=False)
ytrain.to_csv(os.path.join(OUTPUT_DIR, "ytrain.csv"), index=False)
ytest.to_csv(os.path.join(OUTPUT_DIR, "ytest.csv"), index=False)

print(f"\nClean dataset : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Features      : {FEATURES}")
print(f"Train split   : {Xtrain.shape[0]:,} rows (faulty rate {ytrain.mean():.1%})")
print(f"Test split    : {Xtest.shape[0]:,} rows (faulty rate {ytest.mean():.1%})")
print(f"Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv to {OUTPUT_DIR}")
