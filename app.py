"""
app.py — Startup Success Predictor
Streamlit web app that loads the saved XGBoost model and predicts
whether a startup is likely to succeed or fail.

Run locally:  streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Startup Success Predictor",
    page_icon="🚀",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Constants ──────────────────────────────────────────────────────────────────
MARKETS = [
    "Software", "Biotechnology", "Mobile", "E-Commerce", "Curated Web",
    "Health Care", "Games", "Social Media", "Advertising", "Enterprise Software",
    "Clean Technology", "Analytics", "Finance", "Education", "SaaS",
    "Hardware", "Security", "Travel", "Media and Entertainment", "Other",
]

COUNTRY_OPTIONS = {
    "United States":  "USA",
    "United Kingdom": "GBR",
    "Canada":         "CAN",
    "India":          "IND",
    "Germany":        "DEU",
    "France":         "FRA",
    "Israel":         "ISR",
    "Australia":      "AUS",
    "China":          "CHN",
    "Sweden":         "SWE",
    "Netherlands":    "NLD",
    "Spain":          "ESP",
    "Singapore":      "SGP",
    "Ireland":        "IRL",
    "Finland":        "FIN",
    "Other":          "Other",
}


# ── Model (loaded once and cached) ────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("startup_success_model.pkl")


model = load_model()


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🚀 Startup Success Predictor")
st.markdown(
    "Trained on thousands of Crunchbase-sourced companies, this model predicts "
    "whether a startup will likely **succeed** (get acquired or stay operating) "
    "or **fail** (close down). Fill in the form and click **Predict**."
)
st.divider()


# ── Input form ─────────────────────────────────────────────────────────────────
with st.form("predict_form"):

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("#### Company")
        market = st.selectbox(
            "Industry / Market",
            MARKETS,
            help="Pick the category that best describes the startup's focus.",
        )
        country_name = st.selectbox(
            "Country",
            list(COUNTRY_OPTIONS.keys()),
            help="Where the company is headquartered.",
        )
        founded_year = st.slider(
            "Founded Year",
            min_value=2000,
            max_value=2024,
            value=2015,
            help="The year the startup was incorporated.",
        )
        last_funding_year = st.slider(
            "Last Funding Year",
            min_value=2000,
            max_value=2024,
            value=2022,
            help=(
                "The year of the most recent funding round. "
                "A long gap between founding and last raise signals sustained "
                "investor interest — a key success indicator."
            ),
        )

    with right:
        st.markdown("#### Funding")
        funding_total = st.number_input(
            "Total Funding Raised (USD)",
            min_value=0,
            max_value=1_000_000_000,
            value=5_000_000,
            step=100_000,
            format="%d",
            help="Total capital raised across all rounds.",
        )
        funding_rounds = st.number_input(
            "Number of Funding Rounds",
            min_value=1,
            max_value=20,
            value=2,
            help="How many distinct rounds (seed, A, B, …) the company has completed.",
        )

        with st.expander("Optional: Funding breakdown (leave at 0 if unknown)"):
            seed    = st.number_input("Seed ($)",           min_value=0, value=0, step=10_000)
            venture = st.number_input("Venture Capital ($)", min_value=0, value=0, step=100_000)
            angel   = st.number_input("Angel ($)",          min_value=0, value=0, step=10_000)
            round_a = st.number_input("Series A ($)",       min_value=0, value=0, step=100_000)
            round_b = st.number_input("Series B ($)",       min_value=0, value=0, step=100_000)
            round_c = st.number_input("Series C ($)",       min_value=0, value=0, step=100_000)

    st.markdown("")  # breathing room
    submitted = st.form_submit_button(
        "Predict", use_container_width=True, type="primary"
    )


# ── Prediction & result ────────────────────────────────────────────────────────
if submitted:

    # ── Validate year ordering ─────────────────────────────────────────────────
    if last_funding_year < founded_year:
        st.warning(
            "Last Funding Year is before Founded Year — "
            "setting fundraising span to 0."
        )

    # ── Build the feature row the pipeline expects ─────────────────────────────
    country_code    = COUNTRY_OPTIONS[country_name]
    company_age_days = max(0, last_funding_year - founded_year) * 365
    # days_to_first_funding: assume first round happened within the first year
    days_to_first_funding = min(365, company_age_days)

    row = {
        "funding_total_usd":     funding_total,
        "funding_rounds":        funding_rounds,
        "founded_year":          founded_year,
        "company_age_days":      company_age_days,
        "days_to_first_funding": days_to_first_funding,
        "seed":                  seed,
        "venture":               venture,
        "equity_crowdfunding":   0,
        "undisclosed":           0,
        "convertible_note":      0,
        "debt_financing":        0,
        "angel":                 angel,
        "grant":                 0,
        "private_equity":        0,
        "post_ipo_equity":       0,
        "post_ipo_debt":         0,
        "secondary_market":      0,
        "product_crowdfunding":  0,
        "round_A":               round_a,
        "round_B":               round_b,
        "round_C":               round_c,
        "round_D":               0,
        "round_E":               0,
        "round_F":               0,
        "round_G":               0,
        "round_H":               0,
        "market":                market,
        "country_code":          country_code,
    }

    proba        = model.predict_proba(pd.DataFrame([row]))[0]
    success_prob = float(proba[1])
    failure_prob = float(proba[0])
    succeeded    = success_prob >= 0.5

    # ── Verdict banner ─────────────────────────────────────────────────────────
    st.divider()
    if succeeded:
        st.success(
            f"### ✅ LIKELY TO SUCCEED\n"
            f"**{success_prob * 100:.1f}%** probability of success"
        )
    else:
        st.error(
            f"### ❌ LIKELY TO FAIL\n"
            f"**{failure_prob * 100:.1f}%** probability of failure"
        )

    # ── Probability gauges ─────────────────────────────────────────────────────
    col_s, col_f = st.columns(2)
    with col_s:
        st.metric("Success Probability", f"{success_prob * 100:.1f}%")
        st.progress(success_prob)
    with col_f:
        st.metric("Failure Probability", f"{failure_prob * 100:.1f}%")
        st.progress(failure_prob)

    # ── Input summary ──────────────────────────────────────────────────────────
    st.divider()
    st.markdown("**What the model used to decide:**")
    fundraising_span = last_funding_year - founded_year
    st.markdown(
        f"- **Fundraising span:** {fundraising_span} year(s) "
        f"({company_age_days:,.0f} days from founding to last raise) — "
        + ("longer span is a strong positive signal" if fundraising_span >= 3
           else "short span; model treats this as limited investor interest")
    )
    st.markdown(
        f"- **Total raised:** ${funding_total:,.0f} across "
        f"{funding_rounds} round(s)"
    )
    st.markdown(f"- **Market:** {market} &nbsp;|&nbsp; **Country:** {country_name}")

    # ── Confidence note ────────────────────────────────────────────────────────
    margin = abs(success_prob - 0.5)
    if margin < 0.10:
        st.info(
            "⚠️ **Borderline prediction** — the probability is within 10% of "
            "the 50% decision boundary. Small changes in funding or timing could "
            "flip this result."
        )
    elif margin < 0.25:
        st.info(
            "ℹ️ **Moderate confidence** — the model has a clear lean but is not "
            "highly certain. Consider this a directional signal, not a verdict."
        )
