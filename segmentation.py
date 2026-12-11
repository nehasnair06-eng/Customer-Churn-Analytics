import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

#Load Cleaned dataset
df = pd.read_csv("outputs/cleaned_data.csv")

os.makedirs("outputs",exist_ok=True)

#1.Churn by customer age group
age_analysis = df.groupby("AgeGroup",observed=True).agg(
    Total_Customers=("Exited","count"),
    Churned_Customers=("Exited","sum"),
    Churn_Rate = ("Exited","mean")
).reset_index()

age_analysis["Churn_Rate"]*=100

print("\n======AGE GROUP ANALYSIS======")
print(age_analysis)

#2.Churn by country
country_analysis = df.groupby("Geography").agg(
    Total_Customers=("Exited","count"),
    Churned_Customers=("Exited","sum"),
    Churn_Rate = ("Exited","mean")
).reset_index()

country_analysis["Churn_Rate"]*=100

print("\n======COUNTRY ANALYSIS======")
print(country_analysis)

#3. Churn by gender
gender_analysis = df.groupby("Gender").agg(
    Total_Customers=("Exited","count"),
    Churned_Customers=("Exited","sum"),
    Churn_Rate = ("Exited","mean")
).reset_index()

gender_analysis["Churn_Rate"]*=100

print("\n======GENDER ANALYSIS======")
print(gender_analysis)

#4.Churn by customer activity
activity_analysis = df.groupby("IsActiveMember").agg(
    Total_Customers=("Exited","count"),
    Churned_Customers=("Exited","sum"),
    Churn_Rate = ("Exited","mean")
).reset_index()

activity_analysis["Churn_Rate"]*=100
activity_analysis["Membership"]=activity_analysis["IsActiveMember"].map({
    0:"Inactive",
    1:"Active"
})

print("\n======ACTIVITY ANALYSIS======")
print(activity_analysis)

#5.Churn by number of products
products_analysis = df.groupby("NumOfProducts").agg(
    Total_Customers=("Exited","count"),
    Churned_Customers=("Exited","sum"),
    Churn_Rate = ("Exited","mean")
).reset_index()

products_analysis["Churn_Rate"]*=100

print("\n======PRODUCTs ANALYSIS======")
print(products_analysis)

#6.Churn by balance segment
balance_analysis = df.groupby("BalanceSegment").agg(
    Total_Customers=("Exited","count"),
    Churned_Customers=("Exited","sum"),
    Churn_Rate = ("Exited","mean")
).reset_index()

balance_analysis["Churn_Rate"]*=100

print("\n======BALANCE ANALYSIS======")
print(balance_analysis)
# Save all analysis results
age_analysis.to_csv("outputs/age_analysis.csv", index=False)
country_analysis.to_csv("outputs/country_analysis.csv", index=False)
gender_analysis.to_csv("outputs/gender_analysis.csv", index=False)
activity_analysis.to_csv("outputs/activity_analysis.csv", index=False)
products_analysis.to_csv("outputs/products_analysis.csv", index=False)
balance_analysis.to_csv("outputs/balance_analysis.csv", index=False)

# 7. Visualize age group churn
plt.figure(figsize=(8, 5))
sns.barplot(data=age_analysis, x="AgeGroup", y="Churn_Rate")
plt.title("Customer Churn Rate by Age Group")
plt.ylabel("Churn Rate (%)")
plt.savefig("outputs/age_segmentation.png")
plt.show()

# 8. Visualize country churn
plt.figure(figsize=(8, 5))
sns.barplot(data=country_analysis, x="Geography", y="Churn_Rate")
plt.title("Customer Churn Rate by Country")
plt.ylabel("Churn Rate (%)")
plt.savefig("outputs/country_segmentation.png")
plt.show()

print("\nAll segmentation reports saved successfully!")