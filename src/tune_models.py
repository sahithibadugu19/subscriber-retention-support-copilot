
"""tune_models.py

Tune Logistic Regression and Random Forest
using 5-fold stratified cross-validation.
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features import create_preprocessor

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold


# 1. Define paths

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Load training data only

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()


# 3. Define cross-validation strategy

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)


# 4. Logistic Regression GridSearchCV

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", create_preprocessor()),
    ("model", LogisticRegression(max_iter=1000)),
])

logistic_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1,
)

logistic_search.fit(X_train, y_train)

logistic_std = logistic_search.cv_results_["std_test_score"][
    logistic_search.best_index_
]

print("\n========== LOGISTIC REGRESSION RESULTS ==========")
print("Parameter combinations:", len(logistic_search.cv_results_["params"]))
print("Total CV fits:", len(logistic_search.cv_results_["params"]) * 5)
print("Best Parameters:", logistic_search.best_params_)
print("Best CV F1:", round(logistic_search.best_score_, 4))
print("CV F1 Standard Deviation:", round(logistic_std, 4))


# 5. Random Forest GridSearchCV

random_forest_pipeline = Pipeline(steps=[
    ("preprocessor", create_preprocessor()),
    ("model", RandomForestClassifier(random_state=42)),
])

random_forest_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5],
}

random_forest_search = GridSearchCV(
    estimator=random_forest_pipeline,
    param_grid=random_forest_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1,
)

random_forest_search.fit(X_train, y_train)

random_forest_std = random_forest_search.cv_results_["std_test_score"][
    random_forest_search.best_index_
]

print("\n========== RANDOM FOREST RESULTS ==========")
print("Parameter combinations:", len(random_forest_search.cv_results_["params"]))
print("Total CV fits:", len(random_forest_search.cv_results_["params"]) * 5)
print("Best Parameters:", random_forest_search.best_params_)
print("Best CV F1:", round(random_forest_search.best_score_, 4))
print("CV F1 Standard Deviation:", round(random_forest_std, 4))


# 6. Save tuning results

tuning_results = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Parameter Combinations": len(logistic_search.cv_results_["params"]),
        "Total CV Fits": len(logistic_search.cv_results_["params"]) * 5,
        "Best Parameters": str(logistic_search.best_params_),
        "Best CV F1": logistic_search.best_score_,
        "CV F1 Standard Deviation": logistic_std,
    },
    {
        "Model": "Random Forest",
        "Parameter Combinations": len(random_forest_search.cv_results_["params"]),
        "Total CV Fits": len(random_forest_search.cv_results_["params"]) * 5,
        "Best Parameters": str(random_forest_search.best_params_),
        "Best CV F1": random_forest_search.best_score_,
        "CV F1 Standard Deviation": random_forest_std,
    },
])

tuning_results.to_csv(
    OUTPUT_DIR / "model_tuning_results.csv",
    index=False,
)

print("\nTuning results saved to outputs/model_tuning_results.csv")
