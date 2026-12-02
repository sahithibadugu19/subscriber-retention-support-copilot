
"""Shared feature definitions, recharge feature engineering and preprocessing."""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REFERENCE_DATE = pd.Timestamp("2026-03-31")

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
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]


def build_recharge_features(
    subscribers: pd.DataFrame,
    recharges: pd.DataFrame,
    reference_date=REFERENCE_DATE,
) -> pd.DataFrame:
    """Build common six-month recharge features for Parts B and D."""

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    reference_date = pd.Timestamp(reference_date)
    start_date = reference_date - pd.DateOffset(months=6)

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )
    recharges["status"] = recharges["status"].astype(str).str.lower()

    recharges_6m = recharges[
        (recharges["recharge_date"] >= start_date)
        & (recharges["recharge_date"] <= reference_date)
    ].copy()

    success_counts = (
        recharges_6m[recharges_6m["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_counts = (
        recharges_6m[recharges_6m["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        recharges_6m[recharges_6m["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency = (
        reference_date - last_success
    ).dt.days.rename("recency_days")

    recharge_features = pd.concat(
        [success_counts, failed_counts, recency], axis=1
    ).reset_index()

    result = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
    )

    result["n_success_6m"] = (
        result["n_success_6m"].fillna(0).astype(int)
    )
    result["n_failed_6m"] = (
        result["n_failed_6m"].fillna(0).astype(int)
    )

    # Keep missing recency values as NaN for model preprocessing.
    return result


def create_preprocessor():
    """Create a fresh preprocessing pipeline for model training."""

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
