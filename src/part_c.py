
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Project paths
ROOT = Path(__file__).resolve().parent.parent

data_path = ROOT / "data" / "clean" / "subscribers.csv"
output_dir = ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

# Load subscriber data
df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)

# Features for clustering
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Test K values from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })

# Display results
metrics_df = pd.DataFrame(results)

print("\nK-Means Results:")
print(metrics_df.round(3).to_string(index=False))

# Save results
metrics_df.to_csv(
    output_dir / "cluster_metrics.csv",
    index=False
)

# Plot elbow and silhouette scores
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(metrics_df["K"], metrics_df["Inertia"], marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia")

axes[1].plot(metrics_df["K"], metrics_df["Silhouette"], marker="o")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")

plt.tight_layout()
plt.savefig(output_dir / "clustering_analysis.png")
plt.show()


# TASK 2: Segment Profiling

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

profile = df.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours_watched=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

print("\nSegment Profile:")
print(profile.round(2).to_string(index=False))

# Assign meaningful segment names

segment_names = {
    0: "Budget",
    1: "Regular",
    2: "Premium",
    3: "At-Risk"
}

df["segment_name"] = df["segment_id"].map(segment_names)

# Save segment assignments
segments = df[["subscriber_id", "segment_id", "segment_name"]]

segments.to_csv(
    output_dir / "segments.csv",
    index=False
)

print("\nSegment assignments saved successfully!")
print("Total subscribers:", len(segments))
print(segments.head())

# Manual assignment of a new subscriber

new_subscriber = np.array([[4, 15, 520]])

# Scale using the existing fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate Euclidean distances to all centroids
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_segment = np.argmin(distances)

print("\nNew Subscriber Assignment:")
for i, distance in enumerate(distances):
    print(f"Segment {i}: Distance = {distance:.4f}")

print("Nearest Segment ID:", nearest_segment)
print("Segment Name:", segment_names[nearest_segment])

# Verify using KMeans predict
predicted_segment = kmeans.predict(new_scaled)[0]

print("KMeans predicted segment:", predicted_segment)
print("Assignment matches:", nearest_segment == predicted_segment)

# TASK 3: Collinearity Analysis

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr_matrix = df[correlation_features].corr()

print("\nCorrelation Matrix:")
print(corr_matrix.round(3))

print("\nHighly Correlated Feature Pairs (|r| > 0.9):")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        correlation = corr_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                correlation_features[i],
                "<->",
                correlation_features[j],
                ":",
                round(correlation, 3)
            )

# TASK 3: Spend Prediction

# Use only active subscribers
active_df = df[df["churned"] == 0].copy()

features_spend = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X_spend = active_df[features_spend]
y_spend = active_df["next_cycle_recharge_inr"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_spend,
    y_spend,
    test_size=0.2,
    random_state=42
)

print("\nSpend Prediction Dataset:")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Linear Regression
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

# Ridge Regression
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

# Lasso Regression
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# Hyperparameter tuning
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_grid = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)

lasso_grid = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alphas},
    cv=5,
    scoring="r2"
)

# Fit models
lr_pipeline.fit(X_train, y_train)
ridge_grid.fit(X_train, y_train)
lasso_grid.fit(X_train, y_train)

models = {
    "Linear Regression": (lr_pipeline, None),
    "Ridge Regression": (ridge_grid.best_estimator_, ridge_grid),
    "Lasso Regression": (lasso_grid.best_estimator_, lasso_grid)
}

print("\nSpend Prediction Results:")

for name, (model, grid) in models.items():
    predictions = model.predict(X_test)

    print(f"\n{name}")
    print("Best alpha:", grid.best_params_["model__alpha"] if grid else "N/A")
    print("CV R2:", round(grid.best_score_, 4) if grid else "N/A")
    print("Test R2:", round(r2_score(y_test, predictions), 4))
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))

# Lasso Coefficient Analysis

lasso_best = lasso_grid.best_estimator_

lasso_coefficients = pd.DataFrame({
    "Feature": features_spend,
    "Coefficient": lasso_best.named_steps["model"].coef_
})

print("\nLasso Coefficients:")
print(lasso_coefficients.round(4).to_string(index=False))

zero_features = lasso_coefficients[
    np.isclose(lasso_coefficients["Coefficient"], 0, atol=1e-6)
]["Feature"].tolist()

print("\nFeatures with Zero Coefficients:")
print(zero_features)

# Stability Experiment: Linear Regression vs Ridge

lr_coefficients = []
ridge_coefficients = []

for k in range(5):
    X_subsample = X_train.sample(frac=0.8, random_state=k)
    y_subsample = y_train.loc[X_subsample.index]

    # Linear Regression
    lr_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    lr_model.fit(X_subsample, y_subsample)

    lr_coef = lr_model.named_steps["model"].coef_[
        features_spend.index("hours_watched_per_week")
    ]

    lr_coefficients.append(lr_coef)

    # Ridge Regression with alpha=30
    ridge_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_model.fit(X_subsample, y_subsample)

    ridge_coef = ridge_model.named_steps["model"].coef_[
        features_spend.index("hours_watched_per_week")
    ]

    ridge_coefficients.append(ridge_coef)

# Population standard deviation
lr_std = np.std(lr_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nStability Experiment:")
print("Linear Regression coefficients:", lr_coefficients)
print("Ridge coefficients:", ridge_coefficients)

print("\nCoefficient Standard Deviation:")
print("Linear Regression:", round(lr_std, 4))
print("Ridge Regression:", round(ridge_std, 4))

print("\nRidge is more stable:", ridge_std < lr_std)


# TASK 4: Revenue at Risk

# Load Part B test scores
scores = pd.read_csv(output_dir / "test_scores.csv")

# Remove duplicate churned column before merging
scores = scores.drop(columns=["churned"], errors="ignore")

# Merge test scores with subscriber data
priority_df = scores.merge(
    df,
    on="subscriber_id",
    how="left"
)

# Predict next-cycle recharge using tuned Ridge model
priority_df["predicted_next_recharge_inr"] = (
    ridge_grid.best_estimator_.predict(
        priority_df[features_spend]
    )
)

# Calculate revenue at risk
priority_df["revenue_at_risk_inr"] = (
    priority_df["churn_probability"] *
    priority_df["predicted_next_recharge_inr"]
)

# Select top 15 subscribers
retention_priority = priority_df.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Required columns
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save output
retention_priority.to_csv(
    output_dir / "retention_priority.csv",
    index=False
)

print("\nTop 15 Retention Priority Subscribers:")
print(retention_priority.to_string(index=False))

print(
    "\nTotal Revenue at Risk: ₹",
    round(retention_priority["revenue_at_risk_inr"].sum(), 2)
)

print(
    "Actual Churners in Top 15:",
    retention_priority["churned"].sum()
)

print("\nRetention priority file saved successfully!")


# FINAL VERIFICATION

segments_check = pd.read_csv(output_dir / "segments.csv")
priority_check = pd.read_csv(output_dir / "retention_priority.csv")

# Check segment output
assert len(segments_check) == 2400
assert list(segments_check.columns) == [
    "subscriber_id", "segment_id", "segment_name"
]

# Check retention priority output
assert len(priority_check) == 15
assert list(priority_check.columns) == [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]

# Check manual centroid assignment
assert nearest_segment == predicted_segment

# Check Ridge stability
assert ridge_std < lr_std

# Check revenue ranking
assert priority_check["revenue_at_risk_inr"].is_monotonic_decreasing

print("\n========== FINAL VERIFICATION ==========")
print("All assertions passed successfully!")
print("Segments:", len(segments_check))
print("Priority subscribers:", len(priority_check))
print("Actual churners in Top 15:", priority_check["churned"].sum())
print("Ridge stability:", ridge_std < lr_std)
