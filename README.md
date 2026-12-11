# Telco Customer Churn Prediction

## Project Overview

This machine learning project predicts whether a telecommunications customer will discontinue their service using the IBM Telco Customer Churn dataset.

## Dataset

- 7,043 customer records
- 21 attributes
- Target variable: Churn (Yes or No)

## Machine Learning Models

- K-Nearest Neighbours (KNN)
- Logistic Regression
- Random Forest

## Methodology

- Exploratory Data Analysis
- Data cleaning and preprocessing
- Stratified training and testing split (80:20)
- Baseline model training
- Hyperparameter tuning using GridSearchCV
- Model evaluation and comparison

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision

## Results

Tuned Logistic Regression was selected based on cross-validation F1-score and achieved a test F1-score of 0.6176.

## Installation

Install the required libraries:

`pip install -r requirements.txt`

## Execution

Run the Python implementation:

`python churn_analysis.py`

An internet connection is required to load the dataset.

## Output Files

The experimental results are saved in the results folder:

- best_parameters.csv
- dataset_metadata.csv
- model_comparison.csv

## Author

Shaini Sathiyathas

Machine Learning Coursework