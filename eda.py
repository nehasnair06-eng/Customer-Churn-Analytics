import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

#Load cleaned dataset
df = pd.read_csv("outputs/cleaned_data.csv")
#Create folder for graphs
os.makedirs("outputs/graphs",exist_ok=True)

sns.set_theme(style="whitegrid")

#1.Churn distribution
plt.figure(figsize=(7,5))
sns.countplot(data=df,x="Exited")
plt.title("Customer Churn Distribution")
plt.xlabel("Exited(0=Retained,1=Churned)")
plt.ylabel("Number of Customer")
plt.savefig("outputs/graphs/churn_distribution.png")
plt.show()

#2 Churn by Geography
plt.figure(figsize=(7,5))
sns.barplot(data=df,x="Geography",y="Exited")
plt.title("Customer Rate by Country")
plt.ylabel("Churn Rate")
plt.savefig("outputs/graphs/churn_byy_country.png")
plt.show()

#3. Churn by Age Group
plt.figure(figsize=(8,5))
sns.barplot(data=df,x="AgeGroup",y="Exited")
plt.title("Churn Rate by Age Group")
plt.ylabel("Churn Rate")
plt.savefig("outputs/graphs/churn_by_age.png")
plt.show()

#4. Churn by Gender
plt.figure(figsize=(7,5))
sns.barplot(data=df,x="Gender",y="Exited")
plt.title("Churn Rate by Gender")
plt.ylabel("Churn Rate")
plt.savefig("outputs/graphs/churn_by_gender.png")
plt.show()

#5. Churn by Active Membership
plt.figure(figsize=(7,5))
sns.barplot(data=df,x="IsActiveMember",y="Exited")
plt.title("Churn Rate by Active Membership")
plt.xlabel("0 = Inactive,1=Active")
plt.ylabel("Churn Rate")
plt.savefig("outputs/graphs/churn_by_activity.png")
plt.show()

#6.Churn by Number of products
plt.figure(figsize=(7,5))
sns.barplot(data=df,x="NumOfProducts",y="Exited")
plt.title("Churn Rate by Number of Products")
plt.xlabel("Exited(0=Retained,1=Churned)")
plt.ylabel("Churn Rate")
plt.savefig("outputs/graphs/churn_by_products.png")
plt.show()

#7.Churn by balance segment
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="BalanceSegment", y="Exited")
plt.title("Churn Rate by Balance Segment")
plt.ylabel("Churn Rate")
plt.xticks(rotation=15)
plt.savefig("outputs/graphs/churn_by_balance.png")
plt.show()

print("All EDA graphs generated successfully!")

# Print churn rates for analysis
print("\nCHURN RATE BY COUNTRY")
print(df.groupby("Geography", observed=True)["Exited"].mean() * 100)

print("\nCHURN RATE BY AGE GROUP")
print(df.groupby("AgeGroup", observed=True)["Exited"].mean() * 100)

print("\nCHURN RATE BY GENDER")
print(df.groupby("Gender", observed=True)["Exited"].mean() * 100)

print("\nCHURN RATE BY ACTIVE MEMBERSHIP")
print(df.groupby("IsActiveMember", observed=True)["Exited"].mean() * 100)

print("\nCHURN RATE BY NUMBER OF PRODUCTS")
print(df.groupby("NumOfProducts")["Exited"].mean() * 100)

print("\nCHURN RATE BY BALANCE SEGMENT")
print(df.groupby("BalanceSegment")["Exited"].mean() * 100)
