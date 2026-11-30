
"""analyze_model.py

Analyze Random Forest feature importance and
Logistic Regression coefficients.
"""

import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Load training data
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

# Load the selected Random Forest model
rf_model = joblib.load(OUTPUT_DIR / "churn_model.joblib")


# Feature names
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


# 1. Random Forest feature importance

preprocessor = rf_model.named_steps["preprocessor"]
random_forest = rf_model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
importances = random_forest.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

top_5 = importance_df.head(5)

print("\n========== RANDOM FOREST TOP 5 FEATURES ==========")
print(top_5.to_string(index=False))

importance_df.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)


# 2. Logistic Regression coefficients

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

logistic_preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
])

logistic_model = Pipeline(steps=[
    ("preprocessor", logistic_preprocessor),
    ("model", LogisticRegression(
        C=100,
        max_iter=1000
    ))
])

logistic_model.fit(X_train, y_train)

logistic_feature_names = (
    logistic_model.named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = (
    logistic_model.named_steps["model"]
    .coef_[0]
)

coefficient_df = pd.DataFrame({
    "Feature": logistic_feature_names,
    "Coefficient": coefficients
})

coefficient_df = coefficient_df.sort_values(
    "Coefficient",
    ascending=False
)

print("\n========== TOP POSITIVE LOGISTIC COEFFICIENTS ==========")
print(coefficient_df.head(5).to_string(index=False))

print("\n========== TOP NEGATIVE LOGISTIC COEFFICIENTS ==========")
print(coefficient_df.tail(5).sort_values(
    "Coefficient"
).to_string(index=False))

coefficient_df.to_csv(
    OUTPUT_DIR / "logistic_regression_coefficients.csv",
    index=False
)

print("\nModel interpretation files saved successfully!")
