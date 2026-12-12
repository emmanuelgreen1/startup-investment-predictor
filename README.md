# Startup Investment Predictor

**Will this startup survive? A machine learning model trained on Crunchbase funding data.**

Investors see thousands of startups and back very few. This project predicts whether a startup is likely to **succeed (still operating or acquired)** or **fail (closed)** from its funding history, market and location, and serves the model through an interactive web app.

## How it works
1. **Data**: Crunchbase startup investment dataset (`investments_VC.csv`)
2. **Cleaning**: normalised column names, parsed funding amounts stored as text (e.g. `" 17,50,000 "`) into numbers, handled missing values
3. **Feature engineering**: total funding, funding rounds, founding year, company age, days to first funding, and seed, angel, venture and Series A/B/C amounts. Top markets and countries kept to control cardinality.
4. **Target**: `operating` / `acquired` → success (1), `closed` → failure (0)
5. **Model**: scikit-learn preprocessing pipeline + **XGBoost**, tuned with cross-validated search on ROC AUC
6. **Evaluation**: accuracy, ROC AUC, F1, confusion matrix and feature importance

A plain-language walkthrough of every step is in [`training_explanation.md`](training_explanation.md).

## The app
The Streamlit app lets you enter a startup's market, country, founding year, funding rounds and funding by stage, and returns its **success and failure probability**.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
To retrain the model:
```bash
python startup_success_prediction.py   # baseline pipeline
python xgboost_tuned.py                # tuned XGBoost
```

## Tech stack
Python · pandas · scikit-learn · XGBoost · Streamlit · joblib

---
Built by [Emmanuel Green](https://www.linkedin.com/in/emmanuel-green-3a98abaa)
