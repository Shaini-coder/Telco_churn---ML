# TELCO CUSTOMER CHURN CLASSIFICATION
# TASK 2 - MODEL TRAINING AND TUNING
import os
import joblib
from data_analysis import (
    X_train, y_train, numeric, categorical, SEED
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold, GridSearchCV, cross_val_score
)
import pandas as pd
from IPython.display import display

# ============================================================
# TASK 2 — PREPROCESSING
# ============================================================
# Missing value summary
print("\nTraining data missing values:")
display(X_train[numeric].isna().sum())

print("\nMedian replacement values:")
display(X_train[numeric].median().round(2))


# Data preprocessing
def make_preprocessor(scale=True):
    numerical_steps = [("imputer", SimpleImputer(strategy="median"))]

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

# Model configurations and hyperparameter grids
experiments = {
    "KNN": {
        "model": KNeighborsClassifier(n_neighbors=5),
        "scale": True,
        "parameters": {
            "model__n_neighbors": [5, 15, 25, 35, 51, 75],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]
        }
    },
    "Logistic Regression": {
        "model": LogisticRegression(
            max_iter=3000, random_state=SEED
        ),
        "scale": True,
        "parameters": {
            "model__C": [0.001, 0.01, 0.1, 1, 10],
            "model__class_weight": [None, "balanced"]
        }
    },
    "Random Forest": {
        "model": RandomForestClassifier(
            n_estimators=100, random_state=SEED
        ),
        "scale": False,
        "parameters": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_leaf": [1, 5, 10],
            "model__class_weight": [None, "balanced"]
        }
    }
}

# Five-fold stratified cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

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

    # Setting 1 - Baseline cross-validation
    baseline_scores = cross_val_score(
        pipeline, X_train, y_train,
        scoring="f1", cv=cv, n_jobs=-1
    )

    # Train baseline model
    fitted_models[f"{name} - Baseline"] = pipeline.fit(
        X_train, y_train
    )

    # Setting 2 - Hyperparameter tuning
    search = GridSearchCV(
        pipeline, settings["parameters"],
        scoring="f1", cv=cv, n_jobs=-1,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    fitted_models[f"{name} - Tuned"] = search.best_estimator_

    # Record cross-validation results
    tuning_rows.append({
        "Model": name,
        "Baseline CV F1": baseline_scores.mean(),
        "Baseline CV SD": baseline_scores.std(),
        "Best CV F1": search.best_score_,
        "Best CV SD": search.cv_results_[
            "std_test_score"
        ][search.best_index_],
        "Best parameters": str(search.best_params_)
    })

tuning_results = pd.DataFrame(tuning_rows)
print("\nHYPERPARAMETER TUNING SUMMARY")
display(tuning_results.round(4))

# Select the best model using cross-validation
best_index = tuning_results["Best CV F1"].idxmax()
selected_name = tuning_results.loc[best_index, "Model"]

print("\nBest model based on CV F1:", selected_name)

# Save trained models
os.makedirs("trained_models", exist_ok=True)

joblib.dump(
    fitted_models["KNN - Tuned"],
    "trained_models/tuned_knn.joblib"
)

joblib.dump(
    fitted_models["Logistic Regression - Tuned"],
    "trained_models/tuned_logistic_regression.joblib"
)

joblib.dump(
    fitted_models["Random Forest - Tuned"],
    "trained_models/tuned_random_forest.joblib"
)

print("\nTrained models saved successfully.")