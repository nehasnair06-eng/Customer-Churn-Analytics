
import pandas as pd
import numpy as np

# STEP 1: Load dataset
df = pd.read_csv("data/Churn_Modelling.csv")

print("Original Dataset Shape:", df.shape)

# STEP 2: Remove duplicate records
df = df.drop_duplicates()

# STEP 3: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 4: Remove unnecessary columns
df = df.drop(
    columns=["Year", "CustomerId", "Surname"],
    errors="ignore"
)

# STEP 5: Validate binary columns
df = df[
    df["Exited"].isin([0, 1]) &
    df["HasCrCard"].isin([0, 1]) &
    df["IsActiveMember"].isin([0, 1])
].copy()

# STEP 6: Validate numerical values
df = df[
    df["Age"].between(18, 120) &
    df["CreditScore"].between(0, 1000) &
    df["Tenure"].between(0, 10) &
    df["Balance"].ge(0) &
    df["EstimatedSalary"].ge(0) &
    df["NumOfProducts"].ge(1)
].copy()

# STEP 7: Create AGE GROUPS
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 29, 45, 59, float("inf")],
    labels=["Under 30", "30-45", "46-59", "60+"]
)

# STEP 8: Create CREDIT SCORE BANDS
df["CreditScoreBand"] = pd.cut(
    df["CreditScore"],
    bins=[-float("inf"), 579, 669, float("inf")],
    labels=["Low", "Medium", "High"]
)

# STEP 9: Create TENURE GROUPS
df["TenureGroup"] = pd.cut(
    df["Tenure"],
    bins=[-1, 2, 6, 10],
    labels=["New", "Mid-term", "Long-term"]
)

# STEP 10: Create BALANCE SEGMENTS
positive_balances = df.loc[df["Balance"] > 0, "Balance"]

median_balance = positive_balances.median()

df["BalanceSegment"] = "Zero balance"

df.loc[
    (df["Balance"] > 0) &
    (df["Balance"] <= median_balance),
    "BalanceSegment"
] = "Low balance"

df.loc[
    df["Balance"] > median_balance,
    "BalanceSegment"
] = "High balance"

# STEP 11: Identify HIGH-VALUE CUSTOMERS
balance_threshold = df["Balance"].quantile(0.75)

df["CustomerValue"] = np.where(
    df["Balance"] >= balance_threshold,
    "High-value",
    "Standard"
)

# STEP 12: Check final dataset
print("\nCLEANED DATASET")
print(df.head())

print("\nFINAL SHAPE:")
print(df.shape)

print("\nFINAL COLUMNS:")
print(df.columns.tolist())

print("\nMISSING VALUES:")
print(df.isnull().sum())

# STEP 13: Calculate churn rate
churn_rate = df["Exited"].mean() * 100

print("\nOVERALL CHURN RATE:")
print(round(churn_rate, 2), "%")

# STEP 14: Save cleaned dataset
df.to_csv("outputs/cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully!")
