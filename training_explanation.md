# Startup Success Prediction - Explanation

This document explains what the code does in `startup_success_prediction.py`, step by step, in plain language.

## 1. Load the data

Why:
- We start by reading the dataset from the CSV file.
- The CSV is the raw data source with startup records and their investment details.

How:
- The code uses `pandas.read_csv` to load the file into a `DataFrame`, which is a table-like object.
- `errors='replace'` is used so any unusual characters are handled safely.

Problem solved:
- Converts raw text data into a structured table we can work with.

## 2. Clean column names

Why:
- Some columns in this dataset have extra spaces around their names.
- Normalizing column names makes later code easier to write and less error-prone.

How:
- The script trims whitespace from the column headers.
- It also removes placeholder strings like 'nan' from categorical columns.

Problem solved:
- Prevents mistakes when we refer to column names like `market` instead of ` market `.

## 3. Parse money values

Why:
- The funding amount column uses strings like `" 17,50,000 "`.
- Machine learning models need numeric values, not text.

How:
- `parse_money()` removes commas and other symbols, leaving only digits and dots.
- It converts the cleaned string to a float value.

Problem solved:
- Changes funding amounts into real numbers the model can understand.

## 4. Create model features

Why:
- We need a set of inputs (features) that help predict success.
- Good features include money raised, number of rounds, founding year, and company age.

How:
- The code converts `funding_rounds` and `founded_year` to numbers.
- It converts date columns to actual dates.
- It creates new features like `company_age_days` and `days_to_first_funding`.
- It keeps only the top markets and countries to avoid too many categories.

Problem solved:
- Builds a clean and useful set of inputs for the model.

## 5. Build the binary target label

Why:
- Binary classification needs a two-state label: success or failure.
- The dataset has statuses like `operating`, `acquired`, and `closed`.

How:
- The code maps `acquired` and `operating` to success (`1`).
- It maps `closed` to failure (`0`).
- Rows with missing or unclear `status` are removed.

Problem solved:
- Creates the prediction target the model will learn.

## 6. Preprocess the features with a pipeline

Why:
- Machine learning models require numeric inputs and no missing values.
- Categorical values like `market` and `country_code` must be converted to numbers.

How:
- `SimpleImputer` fills missing numeric values with the median.
- `StandardScaler` scales numeric values so they are comparable.
- `OneHotEncoder` turns categorical labels into binary columns.

Problem solved:
- Transforms raw features into a consistent numeric format for the model.

## 7. Train the model and evaluate

Why:
- We need to learn patterns from historical data.
- Evaluation tells us how well the model predicts new startups.

How:
- The data is split into training and test sets.
- A logistic regression model is trained on the training data.
- The model is evaluated on the test data using accuracy, ROC AUC, confusion matrix, and a classification report.

Problem solved:
- Teaches the model to predict success vs failure and measures its performance.

## 8. Why this approach?

- Logistic regression is a good starting model for binary classification.
- The preprocessing pipeline makes the process repeatable and safer.
- We use features that are directly tied to startup funding and time.
- Evaluation on a separate test set helps estimate how the model performs on new startups.
