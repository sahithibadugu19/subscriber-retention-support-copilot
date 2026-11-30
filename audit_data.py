
import pandas as pd
import os

# ==========================================
# 1. LOAD RAW SUBSCRIBER DATA
# ==========================================

subscribers = pd.read_csv("data/raw/subscribers.csv")

print("\n========== RAW SUBSCRIBER DATA AUDIT ==========")

# Dataset shape
print("\nDataset shape:")
print(subscribers.shape)

# Data types
print("\nColumn data types:")
print(subscribers.dtypes)

# Missing values count
print("\nMissing values count:")
print(subscribers.isnull().sum())

# Missing values percentage
print("\nMissing values percentage:")
print((subscribers.isnull().mean() * 100).round(2))

# Exact duplicate rows
print("\nExact duplicate rows:")
print(subscribers.duplicated().sum())

# Distinct subscriber IDs
print("\nDistinct subscriber IDs:")
print(subscribers["subscriber_id"].nunique())

# Blank age values
print("\nBlank age values:")
print(subscribers["age"].isna().sum())

# Invalid ages
raw_age = pd.to_numeric(subscribers["age"], errors="coerce")

invalid_age_count = (
    raw_age.notna() &
    ((raw_age < 10) | (raw_age > 100))
).sum()

print("\nAge values outside 10-100:")
print(invalid_age_count)

# Blank payment modes
print("\nBlank payment modes:")
print(subscribers["payment_mode"].isna().sum())

# Distinct raw city spellings
print("\nDistinct raw city spellings:")
print(subscribers["city"].nunique())

# Distinct raw auto-renew spellings
print("\nDistinct raw auto-renew spellings:")
print(subscribers["auto_renew"].nunique())

# Blank next-cycle recharge values
print("\nBlank next-cycle recharge values:")
print(subscribers["next_cycle_recharge_inr"].isna().sum())


# ==========================================
# 2. REMOVE EXACT DUPLICATE ROWS
# ==========================================

subscribers = subscribers.drop_duplicates()

print("\n========== SUBSCRIBER CLEANING ==========")

print("\nShape after removing duplicates:")
print(subscribers.shape)

print("\nDuplicate subscriber IDs after cleaning:")
print(subscribers["subscriber_id"].duplicated().sum())


# ==========================================
# 3. CLEAN AGE VALUES
# ==========================================

subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

subscribers.loc[
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100),
    "age"
] = pd.NA

print("\nMissing ages after cleaning:")
print(subscribers["age"].isna().sum())


# ==========================================
# 4. STANDARDISE CITY NAMES
# ==========================================

print("\nCity values before cleaning:")
print(subscribers["city"].value_counts())

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.title()
)

city_mapping = {
    "Bombay": "Mumbai",
    "New Delhi": "Delhi",
    "Madras": "Chennai",
    "Bangalore": "Bengaluru",
    "Hyd": "Hyderabad",
    "Calcutta": "Kolkata"
}

subscribers["city"] = subscribers["city"].replace(
    city_mapping
)

print("\nFinal city counts:")
print(subscribers["city"].value_counts())


# ==========================================
# 5. STANDARDISE AUTO-RENEW VALUES
# ==========================================

print("\nAuto-renew values before cleaning:")
print(subscribers["auto_renew"].value_counts())

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.title()
)

auto_renew_mapping = {
    "Y": "Yes",
    "N": "No"
}

subscribers["auto_renew"] = subscribers["auto_renew"].replace(
    auto_renew_mapping
)

print("\nFinal auto-renew counts:")
print(subscribers["auto_renew"].value_counts())


# ==========================================
# 6. CHECK PAYMENT MODE
# ==========================================

print("\nPayment mode counts:")
print(subscribers["payment_mode"].value_counts(dropna=False))


# ==========================================
# 7. SAVE CLEANED SUBSCRIBER DATA
# ==========================================

os.makedirs("data/clean", exist_ok=True)

subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

print("\n========== FINAL CLEANED SUBSCRIBER RESULTS ==========")

print("\nCleaned subscribers data saved successfully!")

print("\nFinal subscribers shape:")
print(subscribers.shape)

print("\nMissing ages:")
print(subscribers["age"].isna().sum())

print("\nMissing payment modes:")
print(subscribers["payment_mode"].isna().sum())

print("\nChurned subscribers:")
print(subscribers["churned"].sum())

print("\nChurn percentage:")
print(round(subscribers["churned"].mean() * 100, 2))

print("\nFinal column names:")
print(subscribers.columns.tolist())

print("\nChurn column data type:")
print(subscribers["churned"].dtype)

print("\n========== SUBSCRIBER AUDIT AND CLEANING COMPLETED ==========")
