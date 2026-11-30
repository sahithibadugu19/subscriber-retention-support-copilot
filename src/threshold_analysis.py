
"""threshold_analysis.py

Select probability thresholds using validation data
and business cost.
"""

import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score


# 1. Paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Load training and validation data

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_val = pd.read_csv(DATA_DIR / "X_val.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze()


# 3. Feature columns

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


# 4. Preprocessing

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


# 5. Tuned models

models = {
    "Logistic Regression": LogisticRegression(
        C=100,
        max_iter=1000
    ),

    "Random Forest": RandomForestClassifier(
        max_depth=8,
        max_features=5,
        n_estimators=100,
        random_state=42
    )
}


# 6. Threshold values

thresholds = [
    round(value, 2)
    for value in [0.10, 0.15, 0.20, 0.25, 0.30,
                  0.35, 0.40, 0.45, 0.50, 0.55,
                  0.60, 0.65, 0.70, 0.75, 0.80,
                  0.85, 0.90]
]


# 7. Train models and calculate validation costs

all_results = []
best_thresholds = {}

for model_name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    model_results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        cost = (1200 * fn) + (300 * fp)

        result = {
            "Model": model_name,
            "Threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "Cost": cost
        }

        model_results.append(result)
        all_results.append(result)

    model_df = pd.DataFrame(model_results)

    best_row = model_df.loc[model_df["Cost"].idxmin()]

    best_thresholds[model_name] = best_row["Threshold"]

    print(f"\n========== {model_name} ==========")
    print("Best threshold:", best_row["Threshold"])
    print("Minimum validation cost:", best_row["Cost"])
    print("Validation F1:", round(best_row["F1"], 3))
    print("Validation precision:", round(best_row["Precision"], 3))
    print("Validation recall:", round(best_row["Recall"], 3))


# 8. Save all threshold results

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "threshold_analysis.csv",
    index=False
)


# 9. Save selected thresholds

threshold_df = pd.DataFrame([
    {"Model": name, "Best Threshold": threshold}
    for name, threshold in best_thresholds.items()
])

threshold_df.to_csv(
    OUTPUT_DIR / "best_thresholds.csv",
    index=False
)

print("\n========== SELECTED THRESHOLDS ==========")
print(threshold_df.to_string(index=False))

print("\nThreshold analysis saved successfully!")
