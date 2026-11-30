
import pandas as pd
import sqlite3

# Connect to database
connection = sqlite3.connect("data/tataplay.db")

# Read SQL queries
with open("sql/queries.sql", "r") as file:
    sql_text = file.read()

queries = [
    query.strip()
    for query in sql_text.split(";")
    if query.strip()
]

print("Number of SQL queries:", len(queries))

# QUERY 1: Revenue by plan
result1 = pd.read_sql_query(queries[0], connection)

print("\nQUERY 1: Revenue by plan")
print(result1.to_string(index=False))

# QUERY 2: Never successfully recharged
result2 = pd.read_sql_query(queries[1], connection)

print("\nQUERY 2: Subscribers who never successfully recharged")
print("Total subscribers:", len(result2))
print("Subscribers with zero tenure:", (result2["tenure_months"] == 0).sum())

# QUERY 3: City ranking
result3 = pd.read_sql_query(queries[2], connection)

print("\nQUERY 3: Rank 1 subscribers in each city")

rank1_counts = (
    result3[result3["rank_position"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
)

print(rank1_counts)

print("\nKolkata top 4 subscribers:")
kolkata = result3[result3["city"] == "Kolkata"]
print(kolkata.head(4).to_string(index=False))

# QUERY 4: Running total
result4 = pd.read_sql_query(queries[3], connection)

print("\nQUERY 4: Running total for TP00010")
print(result4.to_string(index=False))

if not result4.empty:
    print("\nFinal running total:", result4["running_total"].iloc[-1])

# PANDAS GROUPBY VERIFICATION
subscribers_df = pd.read_csv("data/clean/subscribers.csv")
recharges_df = pd.read_csv("data/clean/recharges.csv")
plans_df = pd.read_csv("data/clean/plans.csv")

merged = recharges_df.merge(subscribers_df, on="subscriber_id")
merged = merged.merge(plans_df, on="plan_id")

successful = merged[merged["status"] == "success"]

grouped = successful.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    average_recharge=("amount_inr", "mean"),
    unique_subscribers=("subscriber_id", "nunique")
)

print("\nPANDAS GROUPBY VERIFICATION:")
print(grouped.round(2))

connection.close()

print("\nAll four SQL queries executed successfully!")
print(grouped.round(2))
print("\nPremium plan verification:", grouped.loc["Premium"].to_dict())