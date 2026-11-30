import pandas as pd

plans = pd.read_csv("data/raw/plans.csv")

print("Plans dataset:")
print(plans)

print("\nPlans dataset shape:")
print(plans.shape)

print("\nPlans columns:")
print(plans.columns)
# Save plans without modifying anything
plans.to_csv("data/clean/plans.csv", index=False)

print("\nPlans dataset saved successfully!")