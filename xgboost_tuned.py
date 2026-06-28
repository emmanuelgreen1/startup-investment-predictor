"""
xgboost_tuned.py

Tune the XGBoost model with RandomizedSearchCV, then produce:
  1. Feature importance bar chart  (feature_importance.png)
  2. Confusion matrix heatmap      (confusion_matrix.png)
  3. Final Accuracy, ROC AUC, F1 printed to console
  4. Saved model file              (startup_success_model.pkl)
"""

import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend — saves to file without a display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    roc_auc_score, classification_report,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier

# Reuse all preprocessing from the original script
from startup_success_prediction import (
    DATA_PATH, load_data, extract_features, build_target, create_pipeline,
)

# ── Feature lists (must match the original script) ────────────────────────────
NUMERIC_FEATURES = [
    "funding_total_usd", "funding_rounds", "founded_year",
    "company_age_days", "days_to_first_funding",
    "seed", "venture", "equity_crowdfunding", "undisclosed",
    "convertible_note", "debt_financing", "angel", "grant",
    "private_equity", "post_ipo_equity", "post_ipo_debt",
    "secondary_market", "product_crowdfunding",
    "round_A", "round_B", "round_C", "round_D",
    "round_E", "round_F", "round_G", "round_H",
]
CATEGORICAL_FEATURES = ["market", "country_code"]


# ── Data preparation ───────────────────────────────────────────────────────────
def prepare_data():
    df = load_data(DATA_PATH)
    df = extract_features(df)
    df = build_target(df)
    feature_df = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["target"]].copy()
    X = feature_df.drop(columns=["target"])
    y = feature_df["target"]
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)


# ── Hyperparameter search ──────────────────────────────────────────────────────
def tune_xgboost(X_train, y_train):
    """Run RandomizedSearchCV over XGBoost hyperparameters."""
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    base_clf = XGBClassifier(
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    pipeline = create_pipeline(base_clf, NUMERIC_FEATURES, CATEGORICAL_FEATURES)

    # Search space — covers depth, learning rate, regularisation, and sampling
    param_dist = {
        "classifier__n_estimators":    [100, 200, 300, 500],
        "classifier__max_depth":       [3, 4, 5, 6],
        "classifier__learning_rate":   [0.01, 0.05, 0.1, 0.2],
        "classifier__subsample":       [0.7, 0.8, 0.9, 1.0],
        "classifier__colsample_bytree":[0.7, 0.8, 0.9, 1.0],
        "classifier__min_child_weight":[1, 3, 5],
        "classifier__gamma":           [0, 0.1, 0.2],
        "classifier__reg_alpha":       [0, 0.1, 0.5],
        "classifier__reg_lambda":      [1.0, 1.5, 2.0],
    }

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=30,           # 30 random combos × 5 folds = 150 fits
        scoring="roc_auc",
        cv=5,
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )

    print("\nRunning RandomizedSearchCV  (30 trials × 5-fold CV = 150 fits) ...")
    print("This may take 2-5 minutes depending on your hardware.\n")
    search.fit(X_train, y_train)

    print("\nBest hyperparameters found:")
    for k, v in search.best_params_.items():
        print(f"  {k.replace('classifier__', '')}: {v}")
    print(f"\nBest cross-validated ROC AUC: {search.best_score_:.4f}")

    return search.best_estimator_


# ── Feature importance chart ───────────────────────────────────────────────────
def plot_feature_importance(pipeline, top_n=20, save_path="feature_importance.png"):
    preprocessor = pipeline.named_steps["preprocessor"]
    raw_names    = preprocessor.get_feature_names_out()
    # Strip sklearn prefixes: "num__funding_total_usd" → "funding_total_usd"
    clean_names  = [n.split("__", 1)[-1] for n in raw_names]

    importances = pipeline.named_steps["classifier"].feature_importances_
    top_idx     = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))
    ax.barh(
        [clean_names[i] for i in top_idx],
        importances[top_idx],
        color=colors,
        edgecolor="white",
    )
    ax.set_xlabel("Importance Score  (XGBoost gain)", fontsize=12)
    ax.set_title(f"Top {top_n} Features — Tuned XGBoost", fontsize=14, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ── Confusion matrix heatmap ───────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, save_path="confusion_matrix.png"):
    cm     = confusion_matrix(y_test, y_pred)
    labels = ["Failed (0)", "Succeeded (1)"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Count"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix — Tuned XGBoost", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print(" XGBoost Hyperparameter Tuning — Startup Success Prediction")
    print("=" * 60)

    X_train, X_test, y_train, y_test = prepare_data()
    best_pipeline = tune_xgboost(X_train, y_train)

    y_pred  = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_proba)
    f1       = f1_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print(" FINAL TUNED MODEL PERFORMANCE")
    print("=" * 60)
    print(f"  Accuracy : {accuracy:.4f}  ({accuracy * 100:.1f}%)")
    print(f"  ROC AUC  : {roc_auc:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Failed", "Succeeded"]))

    plot_feature_importance(best_pipeline)
    plot_confusion_matrix(y_test, y_pred)

    model_path = "startup_success_model.pkl"
    joblib.dump(best_pipeline, model_path)
    print(f"\nModel saved to: {model_path}")
    print("All done. Check feature_importance.png, confusion_matrix.png, and startup_success_model.pkl")


if __name__ == "__main__":
    main()
