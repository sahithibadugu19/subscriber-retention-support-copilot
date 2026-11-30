

"""tune_models.py

Tune Logistic Regression and Random Forest
using 5-fold stratified cross-validation.
"""

import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV, StratifiedKFold


# 1. Define paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Load training data only

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()


# 3. Define feature columns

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


# 4. Create preprocessing pipeline

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
])


# 5. Define cross-validation strategy

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 6. Logistic Regression GridSearchCV

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

print("\nTuning Logistic Regression...")
logistic_search.fit(X_train, y_train)


# 7. Random Forest GridSearchCV

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

print("\nTuning Random Forest...")
rf_search.fit(X_train, y_train)


# 8. Display results

print("\n========== GRID SEARCH RESULTS ==========")

print("\nLOGISTIC REGRESSION")
print("Best parameters:", logistic_search.best_params_)
print("Best mean CV F1:", round(logistic_search.best_score_, 3))

logistic_std = logistic_search.cv_results_["std_test_score"][
    logistic_search.best_index_
]
print("CV F1 standard deviation:", round(logistic_std, 3))


print("\nRANDOM FOREST")
print("Best parameters:", rf_search.best_params_)
print("Best mean CV F1:", round(rf_search.best_score_, 3))

rf_std = rf_search.cv_results_["std_test_score"][
    rf_search.best_index_
]
print("CV F1 standard deviation:", round(rf_std, 3))


# 9. Save results

summary = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Best Parameters": str(logistic_search.best_params_),
        "Mean CV F1": logistic_search.best_score_,
        "CV F1 Std": logistic_std
    },
    {
        "Model": "Random Forest",
        "Best Parameters": str(rf_search.best_params_),
        "Mean CV F1": rf_search.best_score_,
        "CV F1 Std": rf_std
    }
])

summary.to_csv(
    OUTPUT_DIR / "grid_search_results.csv",
    index=False
)

print("\nGrid search results saved successfully!")
