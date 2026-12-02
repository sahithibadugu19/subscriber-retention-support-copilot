
"""threshold_analysis.py

Select probability thresholds using validation data
and business cost.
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
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


# 1. Paths

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# 2. Load training and validation data

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_val = pd.read_csv(DATA_DIR / "X_val.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze()


# 3. Tuned models

models = {
    "Logistic Regression": LogisticRegression(
        C=100,
        max_iter=1000,
    ),

    "Random Forest": RandomForestClassifier(
        max_depth=8,
        max_features=5,
        n_estimators=100,
        random_state=42,
    ),
}


# 4. Threshold values

thresholds = [
    round(value, 2)
    for value in [
        0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50, 0.55,
        0.60, 0.65, 0.70, 0.75, 0.80,
        0.85, 0.90,
    ]
]


# 5. Train models and calculate validation costs

all_results = []
best_thresholds = {}

for model_name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor()),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    model_results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1],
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
            "Cost": cost,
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


# 6. Save all threshold results

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "threshold_analysis.csv",
    index=False,
)


# 7. Save selected thresholds

threshold_df = pd.DataFrame([
    {"Model": name, "Best Threshold": threshold}
    for name, threshold in best_thresholds.items()
])

threshold_df.to_csv(
    OUTPUT_DIR / "best_thresholds.csv",
    index=False,
)

print("\n========== SELECTED THRESHOLDS ==========")
print(threshold_df.to_string(index=False))

print("\nThreshold analysis saved successfully!")
