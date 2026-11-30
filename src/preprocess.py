
"""preprocess.py

Create preprocessing pipeline for numerical
and categorical features.
"""

import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline


# 1. Define feature columns

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


# 2. Numerical preprocessing

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 3. Categorical preprocessing

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 4. Combine both pipelines

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
])


# 5. Verify preprocessing using training data only

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

X_train = pd.read_csv(DATA_DIR / "X_train.csv")

X_train_transformed = preprocessor.fit_transform(X_train)

# Convert sparse output to dense only for checking missing values.
if hasattr(X_train_transformed, "toarray"):
    transformed_array = X_train_transformed.toarray()
else:
    transformed_array = X_train_transformed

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
