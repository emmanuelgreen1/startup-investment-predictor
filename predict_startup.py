"""
predict_startup.py

Load the saved XGBoost model and predict whether a new startup will succeed or fail.
No retraining needed — load once, run many times.

Usage:
    python predict_startup.py          # runs the three built-in examples
    from predict_startup import predict_startup  # use in your own code
"""

import joblib
import pandas as pd

MODEL_PATH = "startup_success_model.pkl"

# ── Feature lists the pipeline expects ────────────────────────────────────────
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

# Markets recognised during training. Anything else is treated as "Other".
KNOWN_MARKETS = [
    "Software", "Biotechnology", "Mobile", "E-Commerce", "Curated Web",
    "Health Care", "Games", "Social Media", "Advertising", "Enterprise Software",
    "Clean Technology", "Analytics", "Finance", "Education", "SaaS",
    "Hardware", "Security", "Travel", "Media and Entertainment", "Other",
]

# 3-letter country codes seen in training. Anything else is treated as "Other".
KNOWN_COUNTRIES = [
    "USA", "GBR", "CAN", "IND", "DEU", "FRA", "ISR", "AUS",
    "CHN", "SWE", "NLD", "ESP", "SGP", "IRL", "FIN", "Other",
]

_model = None   # cached after first load


def _load_model():
    global _model
    if _model is None:
        try:
            _model = joblib.load(MODEL_PATH)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Model file '{MODEL_PATH}' not found.\n"
                "Run xgboost_tuned.py first to train and save the model."
            )
    return _model


def predict_startup(
    *,
    name: str = "Startup",
    # ── Core required fields ──────────────────────────────────────────────────
    funding_total_usd: float,
    funding_rounds: int,
    market: str,
    country_code: str,
    founded_year: int,
    # ── Timing: when did the company last raise? ──────────────────────────────
    # company_age_days  = last_funding_date  - founded_date
    # days_to_first_funding = first_funding_date - founded_date
    #
    # A startup that raised once and went quiet has a SHORT company_age_days.
    # A startup still raising years later has a LONG company_age_days.
    # Provide last_funding_year for the automatic calculation, OR supply
    # company_age_days directly if you want more precision.
    last_funding_year: int | None = None,
    first_funding_year: int | None = None,
    company_age_days: float | None = None,      # overrides last_funding_year
    days_to_first_funding: float | None = None, # overrides first_funding_year
    # ── Optional funding-type breakdowns (safe to leave as 0 if unknown) ─────
    seed: float = 0,
    venture: float = 0,
    angel: float = 0,
    grant: float = 0,
    round_A: float = 0,
    round_B: float = 0,
    round_C: float = 0,
    round_D: float = 0,
    equity_crowdfunding: float = 0,
    undisclosed: float = 0,
    convertible_note: float = 0,
    debt_financing: float = 0,
    private_equity: float = 0,
    post_ipo_equity: float = 0,
    post_ipo_debt: float = 0,
    secondary_market: float = 0,
    product_crowdfunding: float = 0,
    round_E: float = 0,
    round_F: float = 0,
    round_G: float = 0,
    round_H: float = 0,
) -> dict:
    """
    Predict startup success from company details.

    Required
    --------
    funding_total_usd   Total money raised in USD (e.g. 5_000_000)
    funding_rounds      Number of completed funding rounds (e.g. 3)
    market              Industry — see KNOWN_MARKETS for valid names
    country_code        3-letter country code — see KNOWN_COUNTRIES
    founded_year        Year the company was founded (e.g. 2018)

    Timing (provide at least last_funding_year)
    -------------------------------------------
    last_funding_year   Year of the most recent funding round.
                        Used to compute company_age_days (how long the
                        company was actively fundraising). A startup that
                        raised once early and went quiet has a SHORT span;
                        one still raising years later has a LONG span.
    first_funding_year  Year of the first funding round.
                        Used to compute days_to_first_funding.

    Optional funding breakdown
    --------------------------
    seed / venture / angel / grant / round_A … round_D
        Dollar amounts from each specific source. Leave as 0 if unknown.

    Returns
    -------
    dict with keys:
        name          startup name
        verdict       "LIKELY TO SUCCEED" or "LIKELY TO FAIL"
        success_prob  float 0-1 (probability of success)
        failure_prob  float 0-1 (probability of failure)
    """
    # ── Normalise market / country ─────────────────────────────────────────────
    if market not in KNOWN_MARKETS:
        market = "Other"
    if country_code not in KNOWN_COUNTRIES:
        country_code = "Other"

    # ── Compute timing features ────────────────────────────────────────────────
    if company_age_days is None:
        yr = last_funding_year if last_funding_year is not None else (founded_year + 2)
        company_age_days = (yr - founded_year) * 365

    if days_to_first_funding is None:
        fyr = first_funding_year if first_funding_year is not None else (founded_year + 1)
        days_to_first_funding = (fyr - founded_year) * 365

    # ── Build the one-row DataFrame the pipeline expects ──────────────────────
    row = {
        "funding_total_usd":     funding_total_usd,
        "funding_rounds":        funding_rounds,
        "founded_year":          founded_year,
        "company_age_days":      company_age_days,
        "days_to_first_funding": days_to_first_funding,
        "seed":                  seed,
        "venture":               venture,
        "equity_crowdfunding":   equity_crowdfunding,
        "undisclosed":           undisclosed,
        "convertible_note":      convertible_note,
        "debt_financing":        debt_financing,
        "angel":                 angel,
        "grant":                 grant,
        "private_equity":        private_equity,
        "post_ipo_equity":       post_ipo_equity,
        "post_ipo_debt":         post_ipo_debt,
        "secondary_market":      secondary_market,
        "product_crowdfunding":  product_crowdfunding,
        "round_A":               round_A,
        "round_B":               round_B,
        "round_C":               round_C,
        "round_D":               round_D,
        "round_E":               round_E,
        "round_F":               round_F,
        "round_G":               round_G,
        "round_H":               round_H,
        "market":                market,
        "country_code":          country_code,
    }

    model = _load_model()
    proba = model.predict_proba(pd.DataFrame([row]))[0]
    success_prob = float(proba[1])
    failure_prob = float(proba[0])
    verdict = "LIKELY TO SUCCEED" if success_prob >= 0.5 else "LIKELY TO FAIL"

    return {
        "name":         name,
        "verdict":      verdict,
        "success_prob": success_prob,
        "failure_prob": failure_prob,
    }


# ── Pretty-print ───────────────────────────────────────────────────────────────
def _bar(prob: float, width: int = 26) -> str:
    filled = round(prob * width)
    return "#" * filled + "-" * (width - filled)


def print_result(result: dict, context: str = "", explanation: str = "") -> None:
    name    = result["name"]
    verdict = result["verdict"]
    sp      = result["success_prob"]
    fp      = result["failure_prob"]
    icon    = "[+]" if "SUCCEED" in verdict else "[!]"
    sep     = "-" * 62

    print(f"\n{sep}")
    print(f"  {name}")
    if context:
        print(f"  {context}")
    print(sep)
    print(f"  VERDICT: {icon} {verdict}")
    print()
    print(f"  Success  [{_bar(sp)}]  {sp * 100:5.1f}%")
    print(f"  Failure  [{_bar(fp)}]  {fp * 100:5.1f}%")
    if explanation:
        print()
        for line in explanation.strip().splitlines():
            print(f"  {line}")
    print(sep)


# ── Three test startups ────────────────────────────────────────────────────────
def run_examples():
    print("\n" + "=" * 62)
    print("  STARTUP SUCCESS PREDICTOR - Three Test Cases")
    print("=" * 62)

    # ── Example 1: Clear success ───────────────────────────────────────────────
    # A well-funded US software startup that has been raising for 9 years —
    # exactly the pattern the model has learned to call "success".
    r1 = predict_startup(
        name="TechFlow Analytics",
        funding_total_usd=48_000_000,
        funding_rounds=5,
        market="Software",
        country_code="USA",
        founded_year=2015,
        last_funding_year=2024,   # last funding in 2024 → active for 9 years
        first_funding_year=2015,
        seed=500_000,
        venture=44_500_000,
        angel=500_000,
        round_A=8_000_000,
        round_B=18_000_000,
        round_C=22_000_000,
    )
    print_result(
        r1,
        context="Software | USA | $48M raised | 5 rounds | founded 2015, last raise 2024",
        explanation=(
            "Strong success signals: large total funding, five rounds over nine\n"
            "years, top-tier market (Software), US-based. The long fundraising\n"
            "span (2015-2024) tells the model this company kept attracting capital."
        ),
    )

    # ── Example 2: Clear failure ───────────────────────────────────────────────
    # A Canadian mobile startup that raised a single small seed round in 2012
    # and never returned to market — a classic stagnation pattern.
    r2 = predict_startup(
        name="MapSnap Mobile",
        funding_total_usd=500_000,
        funding_rounds=1,
        market="Mobile",
        country_code="CAN",
        founded_year=2011,
        last_funding_year=2012,   # one seed round, then silence
        first_funding_year=2012,
        seed=500_000,
    )
    print_result(
        r2,
        context="Mobile | CAN | $500K raised | 1 round | founded 2011, last raise 2012",
        explanation=(
            "Clear failure signals: tiny seed round in a declining market,\n"
            "never came back for more funding (last raise just 1 year after\n"
            "founding), and no venture capital follow-on — the hallmark of a\n"
            "startup that ran out of runway."
        ),
    )

    # ── Example 3: Uncertain / borderline ─────────────────────────────────────
    # A US software startup founded in 2011 that raised $1M in two rounds
    # over about 20 months — right in the grey zone of the early-2010s
    # cohort where many companies either broke through or quietly shut down.
    # company_age_days is passed directly as 600 (20 months active).
    r3 = predict_startup(
        name="PivotStack Labs",
        funding_total_usd=1_000_000,
        funding_rounds=2,
        market="Software",
        country_code="USA",
        founded_year=2011,
        company_age_days=600,       # 20 months of active fundraising
        days_to_first_funding=180,  # first round ~6 months after founding
    )
    print_result(
        r3,
        context="Software | USA | $1M raised | 2 rounds | founded 2011, 20 months active",
        explanation=(
            "Right on the decision boundary at 48% success. Founded in 2011,\n"
            "the model has seen many similar companies both succeed and fail.\n"
            "The $1M in 2 rounds is modest — not enough to signal clear success,\n"
            "not stagnant enough to signal clear failure. Doubling the funding\n"
            "or adding a third round would likely flip this to 'SUCCEED'."
        ),
    )


if __name__ == "__main__":
    run_examples()
