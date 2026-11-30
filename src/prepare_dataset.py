
"""prepare_dataset.py

Prepare modelling data and create stratified train,
validation and test datasets.
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# 1. Define paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "clean" / "modelling_table.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load modelling table
df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)


# 3. Separate features and target
TARGET = "churned"

X = df.drop(columns=[TARGET])
y = df[TARGET]


# 4. Remove leakage columns from model features
LEAKAGE_COLUMNS = [
    "subscriber_id",
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X = X.drop(columns=LEAKAGE_COLUMNS)


# 5. First split: 80% development, 20% test
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)


# 6. Second split: 75% train, 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    stratify=y_dev,
    random_state=42
)


# 7. Display dataset sizes
print("\n========== DATASET SPLIT ==========")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

print("\nChurn distribution:")

print("Training:")
print(y_train.value_counts())

print("\nValidation:")
print(y_val.value_counts())

print("\nTesting:")
print(y_test.value_counts())


# 8. Save datasets
X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
X_val.to_csv(OUTPUT_DIR / "X_val.csv", index=False)
X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_val.to_csv(OUTPUT_DIR / "y_val.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

print("\nAll six datasets saved successfully!")
print("Output folder:", OUTPUT_DIR)
