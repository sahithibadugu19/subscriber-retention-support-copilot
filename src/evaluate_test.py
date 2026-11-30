
"""evaluate_test.py

Evaluate tuned models on the untouched test dataset.
Use thresholds selected from validation data only.
"""

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)


# 1. Paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Load train and test datasets

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()


# 3. Recover test subscriber IDs using the same split

modelling_df = pd.read_csv(
    CLEAN_DIR / "modelling_table.csv"
)

all_indices = modelling_df.index.to_numpy()
all_targets = modelling_df["churned"]

_, test_indices = train_test_split(
    all_indices,
    test_size=0.20,
    stratify=all_targets,
    random_state=42
)

test_subscriber_ids = modelling_df.loc[
    test_indices, "subscriber_id"
].reset_index(drop=True)

# Confirm ID count matches test rows
assert len(test_subscriber_ids) == len(X_test)


# 4. Feature columns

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


# 5. Preprocessing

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


# 6. Tuned models and validation-selected thresholds

models = {
    "Logistic Regression": {
        "model": LogisticRegression(C=100, max_iter=1000),
        "threshold": 0.20
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            max_depth=8,
            max_features=5,
            n_estimators=100,
            random_state=42
        ),
        "threshold": 0.30
    }
}


# 7. Evaluate both models on test data

test_results = []
selected_rf_pipeline = None
selected_rf_probabilities = None

for model_name, settings in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", settings["model"])
    ])

    # Fit only on training data
    pipeline.fit(X_train, y_train)

    # Predict probabilities on test data
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Use threshold chosen from validation data
    threshold = settings["threshold"]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (1200 * fn) + (300 * fp)

    result = {
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Test Cost": cost
    }

    test_results.append(result)

    print(f"\n========== {model_name} TEST RESULTS ==========")
    for key, value in result.items():
        if key != "Model":
            print(f"{key}: {value}")

    # Save selected Random Forest pipeline
    if model_name == "Random Forest":
        selected_rf_pipeline = pipeline
        selected_rf_probabilities = probabilities


# 8. Save test comparison

test_results_df = pd.DataFrame(test_results)

test_results_df.to_csv(
    OUTPUT_DIR / "final_test_comparison.csv",
    index=False
)


# 9. Save selected model

model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(selected_rf_pipeline, model_path)


# 10. Reload model and verify predictions

loaded_model = joblib.load(model_path)

reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

assert np.allclose(
    selected_rf_probabilities,
    reloaded_probabilities
)

print("\nSaved model reloaded successfully.")
print("Predictions match after reloading.")


# 11. Save final test scores for selected Random Forest

rf_threshold = 0.30

rf_predictions = (
    selected_rf_probabilities >= rf_threshold
).astype(int)

test_scores = pd.DataFrame({
    "subscriber_id": test_subscriber_ids,
    "churn_probability": selected_rf_probabilities,
    "churned": y_test.reset_index(drop=True)
})

test_scores.to_csv(
    OUTPUT_DIR / "test_scores.csv",
    index=False
)

print("\nFinal test scores saved successfully!")
print("Rows saved:", len(test_scores))
print("Model saved to:", model_path)
