
import pandas as pd
import sqlite3
import os

# STEP 1: Read cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# STEP 2: Create database folder
os.makedirs("data", exist_ok=True)

# STEP 3: Connect to SQLite database
connection = sqlite3.connect("data/tataplay.db")

# STEP 4: Store all three tables
subscribers.to_sql(
    "subscribers", connection, if_exists="replace", index=False
)

recharges.to_sql(
    "recharges", connection, if_exists="replace", index=False
)

plans.to_sql(
    "plans", connection, if_exists="replace", index=False
)

print("Database created successfully!")

# STEP 5: Verify all tables
cursor = connection.cursor()

cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
)

print("\nTables in database:")
print(cursor.fetchall())

# STEP 6: Verify row counts
for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    print(f"{table}: {cursor.fetchone()[0]} rows")

# STEP 7: Close database connection
connection.close()

print("\nDatabase verification completed!")
