# TELCO CUSTOMER CHURN CLASSIFICATION
# TASK 2 - MODEL EVALUATION

import os
import pandas as pd
import matplotlib.pyplot as plt

from IPython.display import display

from data_analysis import (
    X_train, X_test, y_train, y_test, metadata
)

from model_training import (
    fitted_models, tuning_results, selected_name, experiments
)

from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    ConfusionMatrixDisplay, roc_curve,
    precision_recall_curve, confusion_matrix
)
# ============================================================
# TASK 2 — FINAL TEST EVALUATION
# ============================================================

def evaluate_model(name, model):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Average precision": average_precision_score(y_test, probabilities)
    }


# Majority-class reference
dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
result_rows = [evaluate_model("Dummy reference", dummy)]

# Evaluate models and display confusion matrices
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for (name, model), ax in zip(fitted_models.items(), axes.flat):
    result_rows.append(evaluate_model(name, model))

    ConfusionMatrixDisplay.from_predictions(
        y_test, model.predict(X_test),
        display_labels=["Stay", "Churn"], colorbar=False, ax=ax
    )
    ax.set_title(name)

plt.tight_layout()
plt.show()

# ============================================================
# ROC AND PRECISION-RECALL CURVES
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for name, model in fitted_models.items():

    if name.endswith("Tuned"):

        probabilities = model.predict_proba(X_test)[:, 1]

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auc_score = roc_auc_score(y_test, probabilities)

        axes[0].plot(
            fpr, tpr,
            label=f"{name} (AUC = {auc_score:.3f})"
        )

        # Precision-recall curve
        precision, recall, _ = precision_recall_curve(
            y_test, probabilities
        )

        ap_score = average_precision_score(
            y_test, probabilities
        )

        axes[1].plot(
            recall, precision,
            label=f"{name} (AP = {ap_score:.3f})"
        )

# ROC reference line
axes[0].plot([0, 1], [0, 1], "k--", label="Random")
axes[0].set_title("ROC Curves - Tuned Models")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()

# Precision-recall reference line
axes[1].axhline(
    y=y_test.mean(), color="black",
    linestyle="--", label="Baseline"
)
axes[1].set_title("Precision-Recall Curves - Tuned Models")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()

plt.tight_layout()
plt.show()

results = pd.DataFrame(result_rows)
print("\nFinal test results:")
display(results.round(4))

# Compare model performance
results.plot.bar(
    x="Model", y=["Precision", "Recall", "F1"], figsize=(12, 5)
)
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.show()

# ============================================================
# MODEL INTERPRETABILITY
# ============================================================

# Logistic Regression coefficients
lr = fitted_models["Logistic Regression - Tuned"]

lr_names = lr.named_steps[
    "preprocessing"
].get_feature_names_out()

coefficients = pd.Series(
    lr.named_steps["model"].coef_[0],
    index=lr_names
).sort_values()

lr_top = pd.concat([
    coefficients.head(6),
    coefficients.tail(6)
])

# Random Forest feature importance
rf = fitted_models["Random Forest - Tuned"]

rf_names = rf.named_steps[
    "preprocessing"
].get_feature_names_out()

importances = pd.Series(
    rf.named_steps["model"].feature_importances_,
    index=rf_names
).nlargest(10).sort_values()

# Display results
print("\nLogistic Regression coefficients:")
display(lr_top.round(4))

print("\nRandom Forest feature importance:")
display(importances.round(4))

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

lr_top.plot.barh(ax=axes[0], color="teal")
axes[0].set_title("Logistic Regression Coefficients")
axes[0].set_xlabel("Coefficient Value")
axes[0].axvline(0, color="black", linestyle="--")

importances.plot.barh(ax=axes[1], color="darkorange")
axes[1].set_title("Random Forest Feature Importance")
axes[1].set_xlabel("Importance Score")

plt.tight_layout()
plt.show()

# ============================================================
# TASK 3 - FAIRNESS AUDIT
# ============================================================

selected_model = fitted_models[f"{selected_name} - Tuned"]
selected_predictions = selected_model.predict(X_test)

fairness_rows = []

for column in ["gender", "SeniorCitizen"]:

    for group in sorted(X_test[column].unique()):

        mask = (X_test[column] == group).values

        actual = y_test[mask]
        predicted = selected_predictions[mask]

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        fairness_rows.append({
            "Attribute": column,
            "Group": group,
            "Customers": mask.sum(),
            "Actual churn rate": actual.mean(),
            "Flag rate": predicted.mean(),
            "Recall": recall_score(
                actual, predicted, zero_division=0
            ),
            "Precision": precision_score(
                actual, predicted, zero_division=0
            ),
            "False positive rate": (
                fp / (fp + tn) if (fp + tn) > 0 else float("nan")
            )
        })

fairness = pd.DataFrame(fairness_rows)

print("\nFairness audit:", selected_name)
display(fairness.round(4))

# Fairness visualisation
labels = (
    fairness["Attribute"] + ": "
    + fairness["Group"].astype(str)
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].barh(
    labels, fairness["Recall"], color="steelblue"
)
axes[0].set_title("Recall by Demographic Group")
axes[0].set_xlabel("Recall")
axes[0].set_xlim(0, 1)

axes[1].barh(
    labels, fairness["False positive rate"],
    color="salmon"
)
axes[1].set_title("False Positive Rate by Group")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_xlim(0, 1)

plt.tight_layout()
plt.show()

# ============================================================
# TASK 2 — RESULTS DISCUSSION
# ============================================================

# Compare baseline and tuned F1 scores
comparison = []

for name in experiments:
    baseline = results.loc[
        results["Model"] == f"{name} - Baseline", "F1"
    ].iloc[0]

    tuned = results.loc[
        results["Model"] == f"{name} - Tuned", "F1"
    ].iloc[0]

    comparison.append([name, baseline, tuned, tuned - baseline])

print("\nBaseline vs Tuned:")
display(pd.DataFrame(comparison, columns=[
    "Model", "Baseline F1", "Tuned F1", "Improvement"
]).round(4))

# Selected model performance
print("\nSelected model:", selected_name)
display(results[results["Model"] == f"{selected_name} - Tuned"].round(4))

# ============================================================
# TASK 3 — FAIRNESS AUDIT OF THE SELECTED MODEL
# ============================================================
selected_model = fitted_models[f"{selected_name} - Tuned"]
selected_predictions = selected_model.predict(X_test)

fairness_rows = []
for column in ["gender", "SeniorCitizen"]:
    for group in sorted(X_test[column].unique()):
        mask = (X_test[column] == group).values
        fairness_rows.append({
            "Attribute": column,
            "Group": group,
            "Customers": mask.sum(),
            "Actual churn rate": y_test[mask].mean(),
            "Flag rate": selected_predictions[mask].mean(),
            "Recall": recall_score(y_test[mask], selected_predictions[mask]),
            "Precision": precision_score(y_test[mask], selected_predictions[mask])
        })
fairness = pd.DataFrame(fairness_rows)
print("\nFairness audit:")
display(fairness.round(3))

# Logistic Regression coefficients (transparency)
lr = fitted_models["Logistic Regression - Tuned"]
coefficients = pd.Series(
    lr.named_steps["model"].coef_[0],
    index=lr.named_steps["preprocessing"].get_feature_names_out()
).sort_values()
print("\nStrongest coefficients:")
display(pd.concat([coefficients.head(5), coefficients.tail(5)]).round(3))

# ============================================================
# SAVE RESULTS
# ============================================================
os.makedirs("results", exist_ok=True)

results.to_csv("results/model_comparison.csv", index=False)
tuning_results.to_csv("results/best_parameters.csv", index=False)
metadata.to_csv("results/dataset_metadata.csv")
fairness.to_csv("results/fairness_audit.csv", index=False)
print("\nAnalysis completed. Results saved in the results folder.")