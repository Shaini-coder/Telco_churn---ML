# TELCO CUSTOMER CHURN CLASSIFICATION
# TASK 1 - DATA ANALYSIS
# Dataset: IBM Telco Customer Churn

# Data handling
import pandas as pd

# Data visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# Data splitting
from sklearn.model_selection import train_test_split

# Display tables
from IPython.display import display

sns.set_theme(style="whitegrid")
SEED = 42
# ============================================================
# TASK 1 — LOAD AND INSPECT THE DATA
# ============================================================

url = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)

# Load the customer churn dataset
try:
    df = pd.read_csv(url)
    print("Dataset loaded successfully.")

except Exception as error:
    print("Unable to load the dataset:", error)
    raise

# Validate required dataset columns
required_columns = [
    "customerID", "Churn", "tenure", "MonthlyCharges",
    "TotalCharges", "Contract", "InternetService", "PaymentMethod"
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Convert TotalCharges to numerical values
blank_charges = df["TotalCharges"].astype(str).str.strip().eq("").sum()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Check customers with missing TotalCharges
print("Tenure of customers with missing TotalCharges:",
      df.loc[df["TotalCharges"].isna(), "tenure"].unique())

# Correct missing charges for customers with zero tenure
df.loc[
    (df["tenure"] == 0) & (df["TotalCharges"].isna()),
    "TotalCharges"
] = 0

print("Missing TotalCharges after correction:",
      df["TotalCharges"].isna().sum())

# Blank TotalCharges belong to new customers (tenure = 0) who have not been billed yet
print("Tenure of customers with missing TotalCharges:",
      df.loc[df["TotalCharges"].isna(), "tenure"].unique())
df.loc[df["tenure"] == 0, "TotalCharges"] = 0

print("Blank TotalCharges values:", blank_charges)
print("Missing TotalCharges values:", df["TotalCharges"].isna().sum())

# Validate numerical features
numerical_columns = ["tenure", "MonthlyCharges", "TotalCharges"]

print("\nNegative values:")
print((df[numerical_columns] < 0).sum())

# Dataset overview
print("Dataset shape:", df.shape)
display(df.head())
df.info()

# Dataset metadata and missing values
metadata = pd.DataFrame({
    "Data type": df.dtypes.astype(str),
    "Missing values": df.isna().sum(),
    "Missing percentage": df.isna().mean() * 100,
    "Unique values": df.nunique()
})

print("\nDataset metadata:")
display(metadata.round(2))

print("\nColumns with missing values:")
display(metadata[metadata["Missing values"] > 0].round(2))

# Check for duplicate records
print("\nDuplicate rows:", df.duplicated().sum())
print("Repeated customer IDs:", df["customerID"].duplicated().sum())

assert df["customerID"].is_unique, "Repeated customer IDs found."

# Validate target labels
assert set(df["Churn"].unique()) == {"Yes", "No"}, "Invalid churn labels."

# Class distribution
class_distribution = pd.DataFrame({
    "Count": df["Churn"].value_counts(),
    "Percentage": df["Churn"].value_counts(normalize=True) * 100
})

display(class_distribution.round(2))

# Visualise class distribution
plt.figure(figsize=(7, 5))
ax = sns.countplot(data=df, x="Churn", order=["No", "Yes"])

for container in ax.containers:
    ax.bar_label(container)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

print("\nTraining set:", X_train.shape)
print("Testing set:", X_test.shape)

# Identify numerical and categorical features
numeric = numerical_columns
categorical = [col for col in X.columns if col not in numeric]

# Combine training features and target for EDA
eda = pd.concat([X_train, y_train], axis=1)

# Numerical statistics
print("\nNumerical statistics:")
display(eda[numeric].describe().round(2))

# Additional statistical measures
print("\nAdditional statistics:")
display(eda[numeric].agg(["median", "var", "skew"]).round(2))

# Categorical statistics
print("\nCategorical statistics:")
display(eda[categorical].astype(str).describe().T)

# ============================================================
# TASK 1 — VISUALIZATIONS
# ============================================================
# ============================================================
# NUMERICAL FEATURE ANALYSIS
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for i, column in enumerate(numeric):

    # Histograms
    sns.histplot(
        data=eda,
        x=column,
        hue="Churn",
        bins=25,
        stat="density",
        common_norm=False,
        ax=axes[0, i]
    )

    axes[0, i].set_title(f"{column} Distribution")

    # Boxplots
    sns.boxplot(
        data=eda,
        x="Churn",
        y=column,
        ax=axes[1, i]
    )

    axes[1, i].set_title(f"{column} by Churn")

fig.suptitle("Numerical Feature Analysis", fontsize=16)

plt.tight_layout()
plt.show()

# Gender and churn analysis
print("\nChurn percentage by gender:")
display((eda.groupby("gender")["Churn"].mean() * 100).round(2))

# Contract type and churn analysis
contract_summary = eda.groupby("Contract")["Churn"].agg(
    Total_Customers="size",
    Churned_Customers="sum",
    Churn_Rate="mean"
)

contract_summary["Churn_Rate"] *= 100

print("\nContract type and churn analysis:")
display(contract_summary.sort_values("Churn_Rate", ascending=False).round(2))

# Customer tenure and churn analysis
tenure_groups = pd.cut(
    eda["tenure"],
    bins=[-1, 12, 24, 48, float("inf")],
    labels=["0-12 Months", "13-24 Months", "25-48 Months", "49+ Months"]
)

tenure_summary = eda.groupby(tenure_groups, observed=True)["Churn"].agg(
    Total_Customers="size", Churn_Rate="mean"
)

tenure_summary["Churn_Rate"] *= 100
display(tenure_summary.round(2))

# Monthly charges and churn analysis
charge_groups = pd.cut(
    eda["MonthlyCharges"],
    bins=[0, 30, 60, 90, float("inf")],
    labels=["0-30", "30-60", "60-90", "90+"],
    include_lowest=True
)

charge_summary = eda.groupby(charge_groups, observed=True)["Churn"].agg(
    Total_Customers="size",
    Churned_Customers="sum",
    Churn_Rate="mean"
)

charge_summary["Churn_Rate"] *= 100
display(charge_summary.round(2))

# ============================================================
# CHURN BY TENURE AND MONTHLY CHARGES
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Churn rate by tenure
tenure_summary["Churn_Rate"].plot.bar(
    ax=axes[0], color="skyblue"
)

axes[0].bar_label(
    axes[0].containers[0], fmt="%.2f%%"
)

axes[0].set_title("Customer Churn Rate by Tenure")
axes[0].set_xlabel("Tenure Group")
axes[0].set_ylabel("Churn Rate (%)")
axes[0].set_ylim(0, 100)
axes[0].tick_params(axis="x", rotation=0)

# Churn rate by monthly charges
charge_summary["Churn_Rate"].plot.bar(
    ax=axes[1], color="lightgreen"
)

axes[1].bar_label(
    axes[1].containers[0], fmt="%.2f%%"
)

axes[1].set_title("Customer Churn Rate by Monthly Charges")
axes[1].set_xlabel("Monthly Charges Group")
axes[1].set_ylabel("Churn Rate (%)")
axes[1].set_ylim(0, 100)
axes[1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.show()

# ============================================================
# CATEGORICAL CHURN ANALYSIS
# ============================================================

# Group 1 - Customer demographics and account details
group1 = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "Contract", "PaperlessBilling", "PaymentMethod", "PhoneService"
]

# Group 2 - Internet and subscribed services
group2 = [
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies"
]

for columns, title in [
    (group1, "Customer Demographics and Account Details"),
    (group2, "Internet and Subscribed Services")
]:
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))

    for column, ax in zip(columns, axes.flat):
        rates = eda.groupby(column)["Churn"].mean() * 100

        print(f"\nChurn rates by {column} (%):")
        display(rates.round(2))

        ax.bar(rates.index.astype(str), rates.values,
               color="steelblue")

        ax.set_title(f"Churn by {column}")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=25)

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

# Correlation heatmap
plt.figure(figsize=(7, 5))
correlation = eda[numeric + ["Churn"]].corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# ============================================================
# TASK 1 — EDA INSIGHTS
# ============================================================

print("\nEDA INSIGHTS")

print(f"Overall churn prevalence: {y.mean():.2%}")
print("Missing TotalCharges values:", df["TotalCharges"].isna().sum())

# Compare numerical features by churn status
display(eda.groupby("Churn")[numeric].mean().round(2))

