# Titanic Survival Prediction with Logistic Regression

This project uses **Logistic Regression** from Scikit-learn to predict whether a Titanic passenger survived. The workflow is implemented in the Jupyter Notebook `Logistic_Regression_with_Scikit_Learn.ipynb`.

## Project Overview

The notebook demonstrates an end-to-end machine learning workflow:

- Load and inspect the Titanic dataset with Pandas.
- Create additional features from existing passenger information.
- Split the data into training and testing sets.
- Handle selected outliers in the training data.
- Build preprocessing pipelines for numerical and categorical features.
- Train a Logistic Regression classification model.
- Generate predictions and evaluate the model.

## Dataset

The notebook expects a CSV file named:

` titanic_data_updated.csv `

Place this file in the same directory as the notebook before running it.

The target column is `Survived`. The notebook also uses passenger features including `Age`, `Fare`, `SibSp`, `Parch`, `Cabin`, `Pclass`, `Sex`, and `Embarked`.

## Feature Engineering

The notebook creates two additional features:

- **Family_Size**: calculated as `SibSp + Parch + 1`.
- **Deck**: extracted from the first character of the `Cabin` value.

## Data Preparation

The dataset is split using an 80/20 train-test split with `random_state=42` and stratification.

The notebook applies:

- Age outlier removal using Z-score.
- Fare outlier handling using the IQR method.

## Preprocessing

A Scikit-learn `ColumnTransformer` combines separate pipelines:

| Features | Preprocessing |
|---|---|
| Age | Mean Imputation + StandardScaler |
| Fare, Family_Size | Median Imputation + MinMaxScaler |
| Sex, Embarked, Deck | Most Frequent Imputation + OneHotEncoder |
| Pclass | Most Frequent Imputation + OrdinalEncoder + MinMaxScaler |

## Machine Learning Model

The project uses Scikit-learn's `LogisticRegression` with:

- `class_weight='balanced'`
- `max_iter=1000`

The preprocessing steps and classifier are combined into a single Scikit-learn Pipeline.

## Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall

## Requirements

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
