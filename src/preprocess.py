
"""preprocess.py

Verify the shared preprocessing pipeline for numerical
and categorical features using training data only.
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features import create_preprocessor


# 1. Define project paths

DATA_DIR = PROJECT_ROOT / "data" / "processed"


# 2. Load training data only

X_train = pd.read_csv(DATA_DIR / "X_train.csv")


# 3. Create and fit shared preprocessing pipeline

preprocessor = create_preprocessor()

X_train_transformed = preprocessor.fit_transform(X_train)


# 4. Convert sparse output to dense for verification

if hasattr(X_train_transformed, "toarray"):
    transformed_array = X_train_transformed.toarray()
else:
    transformed_array = X_train_transformed


# 5. Display preprocessing results

print("========== PREPROCESSING RESULTS ==========")

print("Original training shape:", X_train.shape)
print("Transformed training shape:", transformed_array.shape)

print(
    "Missing values after preprocessing:",
    pd.isna(transformed_array).sum()
)

print(
    "Median age learned from training data:",
    preprocessor.named_transformers_["numeric"]
    .named_steps["imputer"]
    .statistics_[1]
)

print(
    "Scaler mean for tenure:",
    preprocessor.named_transformers_["numeric"]
    .named_steps["scaler"]
    .mean_[0]
)

print("\nPreprocessing verification completed!")
