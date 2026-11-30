
"""build_features.py

Build the Part B modelling dataset by combining clean subscriber
data with recharge behaviour features.

Reference date: 2026-03-31
"""

import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. File paths and reference date
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SUBSCRIBERS_FILE = PROJECT_ROOT / "data" / "clean" / "subscribers.csv"
RECHARGES_FILE = PROJECT_ROOT / "data" / "clean" / "recharges.csv"

OUTPUT_FILE = PROJECT_ROOT / "data" / "clean" / "modelling_table.csv"

REFERENCE_DATE = pd.Timestamp("2026-03-31")
START_DATE = REFERENCE_DATE - pd.DateOffset(months=6)


# --------------------------------------------------
# 2. Load clean datasets
# --------------------------------------------------

subscribers = pd.read_csv(SUBSCRIBERS_FILE)
recharges = pd.read_csv(RECHARGES_FILE)

print("Subscribers shape:", subscribers.shape)
print("Recharges shape:", recharges.shape)


# --------------------------------------------------
# 3. Convert recharge dates and amounts
# --------------------------------------------------

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)


# --------------------------------------------------
# 4. Filter recharge records to the six-month period
# --------------------------------------------------

recharges_6m = recharges[
    (recharges["recharge_date"] >= START_DATE)
    & (recharges["recharge_date"] <= REFERENCE_DATE)
].copy()

print("\nRecharge records in six-month period:", len(recharges_6m))


# --------------------------------------------------
# 5. Count successful and failed recharges
# --------------------------------------------------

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


# --------------------------------------------------
# 6. Calculate recency in days
# --------------------------------------------------

last_successful_recharge = (
    recharges_6m[recharges_6m["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
)

recency = (
    REFERENCE_DATE - last_successful_recharge
).dt.days.rename("recency_days")


# --------------------------------------------------
# 7. Combine recharge features
# --------------------------------------------------

recharge_features = pd.concat(
    [success_counts, failed_counts, recency],
    axis=1
).reset_index()

recharge_features = recharge_features.rename(
    columns={"index": "subscriber_id"}
)


# --------------------------------------------------
# 8. Join features to subscriber data
# --------------------------------------------------

modelling_table = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left"
)

# Customers without recharge records get zero counts.
modelling_table["n_success_6m"] = (
    modelling_table["n_success_6m"].fillna(0).astype(int)
)

modelling_table["n_failed_6m"] = (
    modelling_table["n_failed_6m"].fillna(0).astype(int)
)

# Do not fill missing recency values.
# Missing means there was no successful recharge.


# --------------------------------------------------
# 9. Save modelling table
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

modelling_table.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# 10. Display verification results
# --------------------------------------------------

print("\n========== MODELLING TABLE ==========")

print("Final shape:", modelling_table.shape)

print("\nNew feature summary:")
print(
    modelling_table[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].describe()
)

print(
    "\nMissing recency values:",
    modelling_table["recency_days"].isna().sum()
)

print(
    "\nSubscribers with zero successful recharges:",
    (modelling_table["n_success_6m"] == 0).sum()
)

print("\nSaved modelling table to:", OUTPUT_FILE)
