
import pandas as pd
import os

# ==========================================
# 1. LOAD RAW RECHARGE DATA
# ==========================================

recharges = pd.read_csv("data/raw/recharges.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv")

print("\n========== RAW RECHARGE DATA AUDIT ==========")

# Dataset shape
print("\nDataset shape:")
print(recharges.shape)

# Data types
print("\nColumn data types:")
print(recharges.dtypes)

# Missing values count
print("\nMissing values count:")
print(recharges.isnull().sum())

# Missing values percentage
print("\nMissing values percentage:")
print((recharges.isnull().mean() * 100).round(2))

# Exact duplicate rows
print("\nExact duplicate rows:")
print(recharges.duplicated().sum())

# Distinct recharge IDs
print("\nDistinct recharge IDs:")
print(recharges["recharge_id"].nunique())

# Amounts that are not plain numbers
raw_amounts = pd.to_numeric(recharges["amount_inr"], errors="coerce")
print("\nInvalid amount values:")
print(raw_amounts.isna().sum())

# Distinct raw status spellings
print("\nDistinct raw status spellings:")
print(recharges["status"].nunique())

# Orphan subscriber records
orphan_mask = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)

print("\nOrphan subscriber records:")
print(orphan_mask.sum())


# ==========================================
# 2. REMOVE EXACT DUPLICATE ROWS
# ==========================================

recharges = recharges.drop_duplicates()

print("\n========== RECHARGE CLEANING ==========")

print("\nShape after removing duplicates:")
print(recharges.shape)


# ==========================================
# 3. REMOVE ORPHAN SUBSCRIBER RECORDS
# ==========================================

recharges = recharges[
    recharges["subscriber_id"].isin(
        subscribers["subscriber_id"]
    )
].copy()

print("\nShape after removing orphan records:")
print(recharges.shape)


# ==========================================
# 4. CLEAN RECHARGE AMOUNTS
# ==========================================

recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

bad_amount_mask = recharges["amount_inr"].isna()

print("\nInvalid amounts to rebuild:")
print(bad_amount_mask.sum())

# Map subscriber IDs to monthly recharge amounts
recharge_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

# Replace invalid amounts using monthly recharge amount
recharges.loc[bad_amount_mask, "amount_inr"] = (
    recharges.loc[bad_amount_mask, "subscriber_id"]
    .map(recharge_amounts)
)


# ==========================================
# 5. STANDARDISE RECHARGE STATUS
# ==========================================

recharges["status"] = (
    recharges["status"]
    .str.strip()
    .str.lower()
)

print("\nFinal recharge status counts:")
print(recharges["status"].value_counts())


# ==========================================
# 6. PARSE RECHARGE DATES
# ==========================================

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)


# ==========================================
# 7. SAVE CLEANED RECHARGE DATA
# ==========================================

os.makedirs("data/clean", exist_ok=True)

recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

print("\n========== FINAL CLEANED RECHARGE RESULTS ==========")

print("\nFinal recharge dataset shape:")
print(recharges.shape)

print("\nAll status counts:")
print(recharges["status"].value_counts().to_dict())

print("\nTotal successful recharge amount:")
print(
    recharges.loc[
        recharges["status"] == "success",
        "amount_inr"
    ].sum()
)

print("\nInvalid amounts remaining:")
print(recharges["amount_inr"].isna().sum())

print("\nRecharge data saved successfully!")

print("\n========== RECHARGE AUDIT AND CLEANING COMPLETED ==========")
