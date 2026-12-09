# ============================================================
# TELCO CUSTOMER CHURN CLASSIFICATION
# Machine Learning Project - Tasks 1, 2 and 3
# ============================================================

# Project Introduction:
# This project uses machine learning to predict whether a
# telecommunications customer is likely to leave the company.

# Project Objectives:
# 1. Explore and understand the customer dataset.
# 2. Clean and preprocess customer information.
# 3. Train KNN, Logistic Regression and Random Forest models.
# 4. Evaluate and compare classification model performance.
# 5. Discuss AI ethics and post-deployment strategies.

# Dataset: IBM Telco Customer Churn Dataset
# Data handling
import pandas as pd

# Data visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# Data splitting and hyperparameter tuning
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV
)

# Data preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Machine learning classification models
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

# Model evaluation metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    ConfusionMatrixDisplay
)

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

# TotalCharges contains text; blank values become missing.
# Validate required dataset columns
required_columns = [
    "customerID",
    "Churn",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

print("\nDataset validation:")

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")
else:
    print("All required columns are available.")
# Check blank values before numerical conversion
blank_charges = df["TotalCharges"].astype(str).str.strip().eq("").sum()
missing_before = df["TotalCharges"].isna().sum()

print("\nTotalCharges conversion:")
print("Blank values before conversion:", blank_charges)

# Convert TotalCharges into a numerical data type
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values after conversion
missing_after = df["TotalCharges"].isna().sum()

print("Missing values after conversion:", missing_after)
print("New missing values:", missing_after - missing_before)
print("Updated data type:", df["TotalCharges"].dtype)
# Validate numerical feature values
numerical_columns = ["tenure", "MonthlyCharges", "TotalCharges"]

print("\nNumerical data validation:")

for column in numerical_columns:
    negative_count = (df[column] < 0).sum()

    print(f"{column}: {negative_count} negative values")

    if negative_count > 0:
        print(f"Warning: Invalid values found in {column}")

print("\nTASK 1: DATASET OVERVIEW")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Display the first five records
print("\nFirst five records:")
display(df.head())

# Display all column names
print("\nDataset column names:")
print(df.columns.tolist())

# Display detailed dataset information
print("\nDataset information:")
df.info()

# Dataset metadata and missing value analysis
metadata = pd.DataFrame({
    "Data type": df.dtypes.astype(str),
    "Missing values": df.isna().sum(),
    "Missing percentage": df.isna().mean() * 100,
    "Unique values": df.nunique()
})

print("\nDataset metadata:")
display(metadata.round(2))

# Display columns containing missing values
missing_summary = metadata[metadata["Missing values"] > 0]

print("\nMissing value summary:")

if missing_summary.empty:
    print("No missing values found.")
else:
    display(missing_summary.round(2))
# Check for duplicate records
duplicate_rows = df.duplicated().sum()
duplicate_ids = df["customerID"].duplicated().sum()

print("\nDuplicate record analysis:")
print("Duplicate rows:", duplicate_rows)
print("Repeated customer IDs:", duplicate_ids)

if duplicate_rows == 0 and duplicate_ids == 0:
    print("No duplicate records found.")
else:
    print("Duplicate records detected.")

    if duplicate_rows > 0:
        display(df[df.duplicated(keep=False)])

    if duplicate_ids > 0:
        print("\nRecords with repeated customer IDs:")
        display(df[df["customerID"].duplicated(keep=False)])
assert df["customerID"].is_unique, "Inspect repeated customers before splitting."
# Validate target labels
assert set(df["Churn"].unique()) == {"Yes", "No"}, "Invalid churn labels."

class_distribution = pd.DataFrame({
    "Count": df["Churn"].value_counts(),
    "Percentage": df["Churn"].value_counts(normalize=True) * 100
})

print("\nClass distribution:")
display(class_distribution.round(2))

# Visualise customer churn distribution
plt.figure(figsize=(7, 5))

ax = sns.countplot(
    data=df,
    x="Churn",
    order=["No", "Yes"]
)

# Display customer counts above each bar
for container in ax.containers:
    ax.bar_label(container)

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn Status")
plt.ylabel("Number of Customers")
plt.xticks([0, 1], ["Stayed", "Churned"])
# Visualise customer churn percentages
churn_counts = df["Churn"].value_counts().reindex(["No", "Yes"])

plt.figure(figsize=(6, 6))

plt.pie(
    churn_counts,
    labels=["Stayed", "Churned"],
    autopct="%1.1f%%",
    startangle=90,
    colors=["lightblue", "lightcoral"]
)

plt.title("Customer Churn Percentage")
plt.tight_layout()
plt.show()
plt.tight_layout()
plt.show()


# ============================================================
# SPLIT BEFORE EXPLORING FEATURE–TARGET RELATIONSHIPS
# ============================================================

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

# Descriptive statistics for numerical features
print("\nNumerical statistics — training data:")
display(eda[numeric].describe().round(2))

# Additional statistical measures
additional_stats = pd.DataFrame({
    "Median": eda[numeric].median(),
    "Variance": eda[numeric].var(),
    "Skewness": eda[numeric].skew(),
    "Range": eda[numeric].max() - eda[numeric].min()
})

print("\nAdditional numerical statistics:")
display(additional_stats.round(2))

print("\nCategorical statistics — training data:")
for column in categorical:
    print(f"\n{column}")
    display(
        eda.groupby(column)["Churn"]
        .agg(Customers="size", Churn_rate="mean")
        .round(3)
    )


# ============================================================
# TASK 1 — VISUALIZATIONS
# ============================================================

# Numerical distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for column, ax in zip(numeric, axes):
    sns.histplot(
        data=eda,
        x=column,
        hue="Churn",
        bins=25,
        element="step",
        stat="density",
        common_norm=False,
        ax=ax
    )
    ax.set_title(f"{column} by Churn")

plt.tight_layout()
plt.show()

# Numerical boxplots
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for column, ax in zip(numeric, axes):
    sns.boxplot(data=eda, x="Churn", y=column, ax=ax)
    ax.set_title(f"{column}: Stay (0) vs Churn (1)")

plt.tight_layout()
plt.show()
# Gender and churn analysis
gender_churn = eda.groupby("gender")["Churn"].mean() * 100

print("\nChurn percentage by gender:")
display(gender_churn.round(2))

# Visualise churn rate by gender
plt.figure(figsize=(7, 5))

ax = sns.barplot(
    x=gender_churn.index,
    y=gender_churn.values,
    color="skyblue"
)

ax.bar_label(ax.containers[0], fmt="%.2f%%")

plt.title("Customer Churn Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Churn Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()
# Contract type and churn analysis
contract_summary = eda.groupby("Contract")["Churn"].agg(
    Total_Customers="size",
    Churned_Customers="sum",
    Churn_Rate="mean"
)

# Convert churn rate into percentage
contract_summary["Churn_Rate"] = (
    contract_summary["Churn_Rate"] * 100
)

# Sort contract types by churn rate
contract_summary = contract_summary.sort_values(
    "Churn_Rate", ascending=False
)

print("\nContract type and churn analysis:")
display(contract_summary.round(2))
# Customer tenure and churn analysis
tenure_groups = pd.cut(
    eda["tenure"],
    bins=[-1, 12, 24, 48, float("inf")],
    labels=["0-12 Months", "13-24 Months",
            "25-48 Months", "49+ Months"]
)

tenure_summary = eda.groupby(
    tenure_groups, observed=True
)["Churn"].agg(
    Total_Customers="size",
    Churn_Rate="mean"
)

tenure_summary["Churn_Rate"] *= 100

print("\nCustomer tenure and churn analysis:")
display(tenure_summary.round(2))

# Visualise churn rate by tenure group
plt.figure(figsize=(8, 5))

ax = tenure_summary["Churn_Rate"].plot.bar(
    color="skyblue"
)

ax.bar_label(ax.containers[0], fmt="%.2f%%")

plt.title("Customer Churn Rate by Tenure")
plt.xlabel("Tenure Group")
plt.ylabel("Churn Rate (%)")
plt.ylim(0, 100)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
# Monthly charges and churn analysis
charge_groups = pd.cut(
    eda["MonthlyCharges"],
    bins=[0, 30, 60, 90, float("inf")],
    labels=["0-30", "30-60", "60-90", "90+"],
    include_lowest=True
)

charge_summary = eda.groupby(
    charge_groups, observed=True
)["Churn"].agg(
    Total_Customers="size",
    Churned_Customers="sum",
    Churn_Rate="mean"
)

charge_summary["Churn_Rate"] *= 100

print("\nMonthly charges and churn analysis:")
display(charge_summary.round(2))

# Visualise churn rate by monthly charges
plt.figure(figsize=(8, 5))

ax = charge_summary["Churn_Rate"].plot.bar(
    color="lightgreen"
)

ax.bar_label(ax.containers[0], fmt="%.2f%%")

plt.title("Customer Churn Rate by Monthly Charges")
plt.xlabel("Monthly Charges Group")
plt.ylabel("Churn Rate (%)")
plt.ylim(0, 100)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
# Segment churn rates
# Categorical churn analysis
segment_columns = ["gender", "Contract", "InternetService", "PaymentMethod"]

plt.figure(figsize=(12, 8))

for i, column in enumerate(segment_columns):
    rates = eda.groupby(column)["Churn"].mean() * 100

    plt.subplot(2, 2, i + 1)
    plt.bar(rates.index, rates.values)
    plt.title(f"Churn by {column}")
    plt.ylabel("Churn Rate (%)")
    plt.xticks(rotation=20)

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
# TASK 1 — MEASURED INSIGHTS FOR YOUR REPORT
# ============================================================

print("\nEDA INSIGHTS")

print(
    f"Overall churn prevalence: {y.mean():.2%}. "
    "Class imbalance means accuracy alone may be misleading."
)

print(
    f"TotalCharges has {df['TotalCharges'].isna().sum()} missing "
    "values after numeric conversion. These will be imputed."
)

for column in segment_columns:
    summary = (
        eda.groupby(column)["Churn"]
        .agg(["mean", "size"])
        .sort_values("mean", ascending=False)
    )

    highest = summary.iloc[0]
    lowest = summary.iloc[-1]

    print(
        f"\n{column}: '{summary.index[0]}' has the highest "
        f"training churn rate ({highest['mean']:.2%}, "
        f"n={int(highest['size'])}); '{summary.index[-1]}' "
        f"has the lowest ({lowest['mean']:.2%}, "
        f"n={int(lowest['size'])})."
    )

print("\nMean numerical attributes by churn:")
display(eda.groupby("Churn")[numeric].mean().round(2))

print(
    "\nThese findings show associations, not proof that an "
    "attribute causes churn."
)


# ============================================================
# TASK 2 — PREPROCESSING
# ============================================================
# Missing value handling summary
print("\nMissing value handling - Training data:")

imputation_summary = pd.DataFrame({
    "Missing values": X_train[numeric].isna().sum(),
    "Median replacement": X_train[numeric].median()
})

display(imputation_summary.round(2))
def make_preprocessor(scale=True):
    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        numerical_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]

    return ColumnTransformer([
        ("numerical", Pipeline(numerical_steps), numeric),
        ("categorical", Pipeline(categorical_steps), categorical)
    ])

# ============================================================
# TASK 2 — MODELS AND HYPERPARAMETER SEARCH SPACES
# Experimental settings: BASELINE versus TUNED
# ============================================================

experiments = {
    "KNN": {
        "model": KNeighborsClassifier(n_neighbors=5),
        "scale": True,
        "parameters": {
            "model__n_neighbors": [5, 15, 25],
            "model__weights": ["uniform", "distance"]
        }
    },

    "Logistic Regression": {
        "model": LogisticRegression(
            max_iter=3000,
            random_state=SEED
        ),
        "scale": True,
        "parameters": {
            "model__C": [0.1, 1, 10],
            "model__class_weight": [None, "balanced"]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            n_estimators=100,
            random_state=SEED
        ),
        "scale": False,
        "parameters": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10],
            "model__min_samples_leaf": [1, 5]
        }
    }
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

fitted_models = {}
tuning_rows = []


# ============================================================
# TASK 2 — TRAINING AND TUNING
# ============================================================

for name, settings in experiments.items():
    print(f"\nTraining and tuning: {name}")

    pipeline = Pipeline([
        ("preprocessing", make_preprocessor(settings["scale"])),
        ("model", settings["model"])
    ])

    # Baseline model
    pipeline.fit(X_train, y_train)
    fitted_models[f"{name} - Baseline"] = pipeline

    # Tuned model: all preprocessing is fitted within CV folds.
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=settings["parameters"],
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    fitted_models[f"{name} - Tuned"] = search.best_estimator_

    tuning_rows.append({
        "Model": name,
        "Best CV F1": search.best_score_,
        "Best parameters": str(search.best_params_)
    })

    print("Best parameters:", search.best_params_)
    print("Best cross-validation F1:", round(search.best_score_, 4))

tuning_results = pd.DataFrame(tuning_rows)

print("\nHYPERPARAMETER TUNING SUMMARY")
display(tuning_results)

# Select among tuned candidates BEFORE test evaluation.
selected_name = tuning_results.loc[
    tuning_results["Best CV F1"].idxmax(), "Model"
]

print("\nSelected using training CV:", selected_name)


# ============================================================
# TASK 2 — FINAL TEST EVALUATION
# Do not retune models based on these results.
# ============================================================

def evaluate_model(name, model):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Average precision": average_precision_score(
            y_test, probabilities
        )
    }

# Dummy reference: predicts the majority class.
dummy = DummyClassifier(strategy="prior")
dummy.fit(X_train, y_train)

result_rows = [evaluate_model("Dummy reference", dummy)]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for (name, model), ax in zip(fitted_models.items(), axes.flat):
    result_rows.append(evaluate_model(name, model))

    predictions = model.predict(X_test)

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Stay", "Churn"],
        colorbar=False,
        ax=ax
    )
    ax.set_title(name)

plt.tight_layout()
plt.show()

results = pd.DataFrame(result_rows)

print("\nFINAL TEST RESULTS")
display(results.round(4))

results.set_index("Model")[["Precision", "Recall", "F1"]].plot.bar(
    figsize=(12, 5)
)
plt.title("Baseline versus Tuned Model Performance")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()


# ============================================================
# TASK 2 — RESULTS DISCUSSION
# ============================================================

print("\nMODEL COMPARISON")

for name in experiments:
    baseline = results.loc[
        results["Model"] == f"{name} - Baseline"
    ].iloc[0]

    tuned = results.loc[
        results["Model"] == f"{name} - Tuned"
    ].iloc[0]

    print(
        f"{name}: baseline test F1 = {baseline['F1']:.4f}; "
        f"tuned test F1 = {tuned['F1']:.4f}; "
        f"change = {tuned['F1'] - baseline['F1']:+.4f}"
    )

selected_result = results.loc[
    results["Model"] == f"{selected_name} - Tuned"
].iloc[0]

print(
    f"\nThe candidate selected by training cross-validation was "
    f"{selected_name}. Its test precision was "
    f"{selected_result['Precision']:.4f}, recall was "
    f"{selected_result['Recall']:.4f}, and F1 was "
    f"{selected_result['F1']:.4f}."
)

print(
    "\nTuning does not guarantee improvement on unseen data. "
    "F1 balances precision and recall, while ROC-AUC and average "
    "precision assess ranking. Accuracy alone is insufficient "
    "when the classes are imbalanced."
)


# ============================================================
# TASK 3 — ETHICS AND POST-DEPLOYMENT DISCUSSION
# These are notes to adapt for your written report.
# ============================================================

print("""
TASK 3: AI ETHICS DURING DEVELOPMENT

1. Privacy:
   Customer IDs were excluded from model inputs. Real customer
   data would also require access controls, minimization,
   secure storage and an appropriate lawful purpose.

2. Reliable evaluation:
   The test set was separated before feature exploration.
   Imputation, encoding and scaling were learned inside training
   folds through a pipeline, preventing preprocessing leakage.

3. Fairness:
   This simplified experiment retains demographic attributes.
   A subgroup fairness audit was NOT implemented. Before
   deployment, compare error rates across demographic groups,
   examine proxy variables and assess whether demographic
   predictors are justified. Removing them alone cannot
   guarantee fairness.

4. Transparency:
   Hyperparameters, evaluation metrics and model errors are
   reported. Observed associations are not treated as causes.

5. Responsible use:
   Predictions should support voluntary customer assistance.
   They should not be used to punish customers or unfairly
   restrict access to services.


POST-DEPLOYMENT STRATEGIES

1. Validate on recent customers with a clearly defined future
   churn prediction window and features available at scoring time.

2. Select the decision threshold using validation data,
   outreach costs and staff capacity.

3. Monitor missing values, new categories and changes in
   customer characteristics.

4. Once actual outcomes become available, monitor precision,
   recall, F1, ranking performance and probability calibration.

5. Review subgroup errors, customer complaints and the
   distribution of retention benefits.

6. Provide human review and a way to correct inaccurate data.

7. Retrain using reviewed data, validate updates and retain
   a previous model for rollback.

8. Use controlled experiments to check whether retention
   offers actually reduce churn. Predicting churn does not
   prove that an intervention will prevent it.


LIMITATIONS

- A single random train/test split was used.
- Hyperparameter searches were limited.
- No external or temporal validation was performed.
- No fairness audit or probability calibration was performed.
- The experiment does not establish causal relationships.
- Results do not establish production readiness.
""")


# ============================================================
# SAVE THE MAIN TABLES
# ============================================================

results.to_csv("model_comparison.csv", index=False)
tuning_results.to_csv("best_parameters.csv", index=False)
metadata.to_csv("dataset_metadata.csv")

print("""
FINISHED

Saved:
- model_comparison.csv
- best_parameters.csv
- dataset_metadata.csv

Download these through Colab's Files panel.

For your report, include:
1. Dataset description
2. EDA charts and measured insights
3. Preprocessing and experimental setup
4. Baseline versus tuned results
5. Ethics and post-deployment strategies
6. Conclusion, limitations and references

Dataset source:
https://github.com/IBM/telco-customer-churn-on-icp4d

Library documentation:
https://scikit-learn.org/stable/
""")