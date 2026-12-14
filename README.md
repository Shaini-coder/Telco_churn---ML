
# Telco Customer Churn Classification

## Project Overview

This project uses machine learning to predict customer churn using the IBM Telco Customer Churn dataset.

Three classification algorithms are implemented and compared:

- K-Nearest Neighbours (KNN)
- Logistic Regression
- Random Forest


## Project Structure

- `src/data_analysis.py` - Dataset loading, cleaning and exploratory data analysis.
- `src/model_training.py` - Data preprocessing, model training and hyperparameter tuning.
- `src/evaluation.py` - Model evaluation, performance comparison and saving results.
- `trained_models/` - Saved tuned classification models.
- `results/` - Generated experimental results.
- `requirements.txt` - Required Python libraries.


## Dataset

The IBM Telco Customer Churn dataset is loaded directly from the public IBM GitHub repository.

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```



## Execution

Run the following command from the main project directory:

```bash
python src/evaluation.py
```

This executes the complete data analysis, model training and evaluation workflow.


## Experimental Settings

- Setting 1: Baseline models
- Setting 2: Hyperparameter-tuned models

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision

## Results

Tuned Random Forest was selected based on its cross-validation F1-score (0.6351 ± 0.0171) and achieved a test F1-score of 0.6295 and recall of 75.40%. Tuned Logistic Regression performed closely (cross-validation F1-score 0.6288), and the difference between the two models is within one standard deviation.

The experimental results are saved in the `results/` folder.

