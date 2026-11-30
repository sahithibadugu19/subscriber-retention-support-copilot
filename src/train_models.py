
"""train_models.py

Train baseline and initial machine learning models.
Evaluate using training and validation datasets.
"""

import pandas as pd
from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# 1. Project paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


# 2. Load datasets

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_val = pd.read_csv(DATA_DIR / "X_val.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze()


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


# 5. Define models

models = {
    "Majority Baseline": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    )
}


# 6. Train and evaluate models

results = []

for model_name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    train_predictions = pipeline.predict(X_train)
    val_predictions = pipeline.predict(X_val)

    results.append({
        "Model": model_name,
        "Train Accuracy": accuracy_score(
            y_train, train_predictions
        ),
        "Validation Accuracy": accuracy_score(
            y_val, val_predictions
        ),
        "Validation Precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "Validation Recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "Validation F1": f1_score(
            y_val, val_predictions, zero_division=0
        )
    })


# 7. Display comparison

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.round(3).to_string(index=False))


# 8. Save results

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

results_df.to_csv(
    OUTPUT_DIR / "initial_model_comparison.csv",
    index=False
)

print("\nResults saved to outputs/initial_model_comparison.csv")

# --------------------------------------------------
# 9. Decision Tree depth analysis
# --------------------------------------------------

depth_results = []

for depth in range(1, 11):

    tree_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    tree_pipeline.fit(X_train, y_train)

    train_predictions = tree_pipeline.predict(X_train)
    val_predictions = tree_pipeline.predict(X_val)

    depth_results.append({
        "Max Depth": depth,
        "Train Accuracy": accuracy_score(
            y_train, train_predictions
        ),
        "Validation F1": f1_score(
            y_val, val_predictions,
            zero_division=0
        )
    })


depth_df = pd.DataFrame(depth_results)

print("\n========== DECISION TREE DEPTH ANALYSIS ==========")
print(depth_df.round(3).to_string(index=False))


depth_df.to_csv(
    OUTPUT_DIR / "tree_depth_analysis.csv",
    index=False
)

print("\nDepth analysis saved successfully!")
