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
    ConfusionMatrixDisplay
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

# TASK 3 — AI ETHICS
# Ethics and post-deployment strategies are discussed in the report.

# SAVE RESULTS
os.makedirs("results", exist_ok=True)

results.to_csv("results/model_comparison.csv", index=False)
tuning_results.to_csv("results/best_parameters.csv", index=False)
metadata.to_csv("results/dataset_metadata.csv")

print("\nAnalysis completed. Results saved in the results folder.")
