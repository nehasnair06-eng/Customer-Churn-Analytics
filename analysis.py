import pandas as pd
import numpy as np

#Step 1:Load dataset
df = pd.read_csv("data/Churn_Modelling.csv")

#Step 2:Display first 5 rows
print("FIRST FIVE ROWS")
print(df.head())

#Step 3:Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

#Step 4:Column information
print("\nDATASET INFORMATION")
print(df.info)

#Step 5:Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

#Step 6:Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

#Step 7:Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

#Step 8:Check churn distribution"
print("\nCHURN DISTRIBUTION")
print(df["Exited"].value_counts())

#Step 9: Overall churn percentage
churn_rate = df["Exited"].mean()*100

print("\nOVERALL CHURN RATE")
print(round(churn_rate,2),"%")