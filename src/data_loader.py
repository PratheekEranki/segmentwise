"""
data_loader.py — Simulates pulling and cleaning 200K+ customer profiles from SQL.
In production, replace the synthetic generator with a real DB/S3 connection.
"""

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

RANDOM_SEED = 42
N_CUSTOMERS = 200_000


def generate_synthetic_customers(n: int = N_CUSTOMERS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a realistic synthetic SMB customer dataset."""
    rng = np.random.default_rng(seed)

    segments_raw = rng.choice(["micro", "small", "medium", "growth"], size=n, p=[0.35, 0.35, 0.20, 0.10])

    # Base numeric features per raw segment
    segment_params = {
        "micro":   dict(revenue=5_000,   employees=2,  products=1.2, tenure=1.5, sessions=3,  support=0.8),
        "small":   dict(revenue=40_000,  employees=8,  products=2.5, tenure=3.0, sessions=8,  support=1.5),
        "medium":  dict(revenue=150_000, employees=30, products=4.5, tenure=5.0, sessions=18, support=2.5),
        "growth":  dict(revenue=500_000, employees=90, products=7.0, tenure=7.0, sessions=35, support=4.0),
    }

    annual_revenue, num_employees, num_products = [], [], []
    avg_session_duration, support_tickets, account_tenure_yrs = [], [], []

    for seg in segments_raw:
        p = segment_params[seg]
        annual_revenue.append(max(1_000, rng.normal(p["revenue"], p["revenue"] * 0.4)))
        num_employees.append(max(1, int(rng.normal(p["employees"], p["employees"] * 0.5))))
        num_products.append(max(1, int(rng.normal(p["products"], 0.8))))
        avg_session_duration.append(max(1, rng.normal(p["sessions"], 3)))
        support_tickets.append(max(0, int(rng.poisson(p["support"]))))
        account_tenure_yrs.append(max(0.1, rng.normal(p["tenure"], 1.2)))

    # Derived / behavioral features
    login_freq_monthly = [max(0, rng.normal(s * 4, 5)) for s in avg_session_duration]
    nps_score = [int(np.clip(rng.normal(35, 20), -100, 100)) for _ in range(n)]
    email_open_rate = [np.clip(rng.beta(2, 5), 0, 1) for _ in range(n)]
    last_purchase_days = [max(0, int(rng.exponential(90))) for _ in range(n)]

    # Target: churn (1 = churned within 6 months)
    churn_prob = np.clip(
        0.05
        + 0.15 * (np.array(last_purchase_days) > 180).astype(float)
        + 0.10 * (np.array(num_products) == 1).astype(float)
        + 0.08 * (np.array(support_tickets) > 3).astype(float)
        - 0.05 * (np.array(account_tenure_yrs) > 4).astype(float),
        0.01, 0.95,
    )
    churned = rng.binomial(1, churn_prob).tolist()

    # Target: campaign response (1 = responded to last marketing campaign)
    resp_prob = np.clip(
        0.10
        + 0.20 * np.array(email_open_rate)
        + 0.10 * (np.array(nps_score) > 50).astype(float)
        - 0.05 * (np.array(last_purchase_days) > 120).astype(float),
        0.02, 0.90,
    )
    campaign_response = rng.binomial(1, resp_prob).tolist()

    df = pd.DataFrame({
        "customer_id": [f"CUST_{i:07d}" for i in range(n)],
        "annual_revenue": annual_revenue,
        "num_employees": num_employees,
        "num_products": num_products,
        "avg_session_duration_min": avg_session_duration,
        "login_freq_monthly": login_freq_monthly,
        "support_tickets_last_90d": support_tickets,
        "account_tenure_yrs": account_tenure_yrs,
        "nps_score": nps_score,
        "email_open_rate": email_open_rate,
        "last_purchase_days_ago": last_purchase_days,
        "churned": churned,
        "campaign_response": campaign_response,
    })

    return df


def load_and_clean(path: str | None = None) -> pd.DataFrame:
    """
    Load customer data from a CSV (or generate synthetic data if no path given).
    Applies cleaning: drops duplicates, clips outliers, fills missing values.
    """
    if path and os.path.exists(path):
        df = pd.read_csv(path)
    else:
        print("[data_loader] No CSV found — generating synthetic dataset...")
        df = generate_synthetic_customers()

    # Basic cleaning
    df = df.drop_duplicates(subset="customer_id")
    df = df.dropna(subset=["annual_revenue", "num_employees"])

    # Clip extreme outliers (beyond 99.5th percentile) for numeric cols
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = {"churned", "campaign_response"}
    for col in numeric_cols:
        if col in exclude:
            continue
        upper = df[col].quantile(0.995)
        df[col] = df[col].clip(upper=upper)

    # Fill remaining NAs with median
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    print(f"[data_loader] Loaded {len(df):,} customer records.")
    return df


if __name__ == "__main__":
    df = load_and_clean()
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/customers.csv", index=False)
    print(df.head())
    print(df.describe())
