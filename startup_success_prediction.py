"""
startup_success_prediction.py

Build a binary classification model to predict whether a startup will likely fail or succeed.
This script uses Crunchbase-style investment data from Kaggle.

The goal:
- load and clean the dataset
- create a binary target label from startup status
- convert text and money fields into numeric features
- train a machine learning model
- evaluate model performance
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


DATA_PATH = Path("archive (2)/investments_VC.csv")


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load the CSV dataset with a robust encoding path."""
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        df = pd.read_csv(f, engine="python")
    return df


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace from column names and normalize text columns."""
    df = df.rename(columns={col: col.strip() for col in df.columns})
    df["market"] = df["market"].astype(str).str.strip().replace({"nan": pd.NA})
    df["country_code"] = df["country_code"].astype(str).str.strip().replace({"nan": pd.NA})
    df["state_code"] = df["state_code"].astype(str).str.strip().replace({"nan": pd.NA})
    return df


def parse_money(value):
    """Convert money strings like ' 17,50,000 ' into a numeric value."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text == "-" or text == "":
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create cleaned numeric and categorical features for modeling."""
    df = clean_column_names(df)

    df["funding_total_usd"] = df["funding_total_usd"].apply(parse_money)
    df["funding_rounds"] = pd.to_numeric(df["funding_rounds"], errors="coerce")
    df["founded_year"] = pd.to_numeric(df["founded_year"], errors="coerce")

    df["founded_at"] = pd.to_datetime(df["founded_at"], errors="coerce")
    df["first_funding_at"] = pd.to_datetime(df["first_funding_at"], errors="coerce")
    df["last_funding_at"] = pd.to_datetime(df["last_funding_at"], errors="coerce")

    df["company_age_days"] = (
        df["last_funding_at"] - df["founded_at"]
    ).dt.days
    df["days_to_first_funding"] = (
        df["first_funding_at"] - df["founded_at"]
    ).dt.days

    # Keep the most important string categories and collapse the long tail.
    top_markets = df["market"].value_counts().nlargest(20).index
    df["market"] = df["market"].where(df["market"].isin(top_markets), "Other")

    top_countries = df["country_code"].value_counts().nlargest(15).index
    df["country_code"] = df["country_code"].where(
        df["country_code"].isin(top_countries), "Other"
    )

    return df


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    """Build a binary label: 1 for success, 0 for failure."""
    df = df[df["status"].isin(["acquired", "operating", "closed"])].copy()
    df["target"] = df["status"].map({"acquired": 1, "operating": 1, "closed": 0})
    return df


def create_pipeline(classifier, numeric_features, categorical_features):
    """Create a scikit-learn pipeline with preprocessing and a classifier."""
    numeric_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


def run_training(csv_path: Path):
    df = load_data(csv_path)
    df = extract_features(df)
    df = build_target(df)

    selected_features = [
        "funding_total_usd",
        "funding_rounds",
        "founded_year",
        "company_age_days",
        "days_to_first_funding",
        "seed",
        "venture",
        "equity_crowdfunding",
        "undisclosed",
        "convertible_note",
        "debt_financing",
        "angel",
        "grant",
        "private_equity",
        "post_ipo_equity",
        "post_ipo_debt",
        "secondary_market",
        "product_crowdfunding",
        "round_A",
        "round_B",
        "round_C",
        "round_D",
        "round_E",
        "round_F",
        "round_G",
        "round_H",
    ]

    for col in selected_features:
        if col not in df.columns:
            raise ValueError(f"Missing feature column: {col}")

    feature_df = df[selected_features + ["market", "country_code", "target"]].copy()
    X = feature_df.drop(columns=["target"])
    y = feature_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=5000, solver="liblinear", class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            use_label_encoder=False,
            eval_metric="logloss",
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            random_state=42,
        ),
    }

    results = []

    for name, classifier in models.items():
        print(f"\nTraining model: {name}")
        pipeline = create_pipeline(
            classifier=classifier,
            numeric_features=selected_features,
            categorical_features=["market", "country_code"],
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        if hasattr(pipeline, "predict_proba"):
            y_proba = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_proba = pipeline.decision_function(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)

        results.append(
            {
                "model": name,
                "accuracy": accuracy,
                "roc_auc": roc_auc,
                "f1": f1,
                "confusion_matrix": confusion_matrix(y_test, y_pred),
                "classification_report": classification_report(y_test, y_pred),
            }
        )

    print("\nComparison results:")
    for result in results:
        print(f"\nModel: {result['model']}")
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"ROC AUC: {result['roc_auc']:.4f}")
        print(f"F1 score: {result['f1']:.4f}")
        print("Confusion Matrix:\n", result["confusion_matrix"])
        print("Classification Report:\n", result["classification_report"])

    best_model = max(results, key=lambda x: x["roc_auc"])
    print(f"\nBest model by ROC AUC: {best_model['model']}\n")
    print("Explanation:")
    print(
        "- class_weight='balanced' adjusts the model to care more about the smaller failure class."
    )
    print("- ROC AUC is a robust metric for imbalanced data because it measures ranking ability.")
    print("- F1 score balances precision and recall, so it matters when failure predictions are rare.")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Please download the CSV into archive (2)/investments_VC.csv"
        )
    run_training(DATA_PATH)


if __name__ == "__main__":
    main()
