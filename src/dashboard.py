"""
dashboard.py — Streamlit dashboard for Segmentwise.
Shows segment-level analytics, churn/response predictions, and SHAP attribution.

Run with:  streamlit run src/dashboard.py
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image

# Allow running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

DATA_DIR = "data"

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Segmentwise — Customer Analytics",
    page_icon="🧩",
    layout="wide",
)

# ── helpers ──────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading customer data…")
def load_segmented() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "customers_segmented.csv")
    if not os.path.exists(path):
        st.error("Run `python src/clustering.py` first to generate customer data.")
        st.stop()
    return pd.read_csv(path)


@st.cache_data(show_spinner="Loading segment profiles…")
def load_profiles() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "segment_profiles.csv")
    if not os.path.exists(path):
        st.error("Run `python src/clustering.py` first to generate segment profiles.")
        st.stop()
    return pd.read_csv(path)


def fmt_pct(v): return f"{v:.1%}"
def fmt_k(v):   return f"${v/1_000:.0f}K"


# ── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧩 Segmentwise")
    st.caption("Customer Analytics")
    st.divider()

    df = load_segmented()
    profiles = load_profiles()

    all_segments = sorted(df["segment"].unique())
    selected_segments = st.multiselect(
        "Filter Segments",
        options=all_segments,
        default=all_segments,
        format_func=lambda s: f"Segment {s}",
    )

    st.divider()
    st.metric("Total Customers", f"{len(df):,}")
    st.metric("Segments", len(all_segments))

df_filtered = df[df["segment"].isin(selected_segments)]

# ── header ───────────────────────────────────────────────────────────────────
st.title("Segmentwise — Customer Segmentation & Behavior Prediction")
st.caption("K-Means clustering · XGBoost churn & campaign-response prediction · SHAP attribution")
st.divider()

# ── KPI row ──────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg Annual Revenue", fmt_k(df_filtered["annual_revenue"].mean()))
col2.metric("Overall Churn Rate",  fmt_pct(df_filtered["churned"].mean()))
col3.metric("Campaign Response",   fmt_pct(df_filtered["campaign_response"].mean()))
col4.metric("Avg Account Tenure",  f'{df_filtered["account_tenure_yrs"].mean():.1f} yrs')

st.divider()

# ── tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Segment Overview", "🗺️ PCA Map", "📈 Model Insights", "🔬 SHAP Attribution"])

# ─── Tab 1 : Segment Overview ─────────────────────────────────────────────
with tab1:
    st.subheader("Segment Profiles")

    prof_filtered = profiles[profiles["segment"].isin(selected_segments)].copy()
    prof_filtered["segment_label"] = "Segment " + prof_filtered["segment"].astype(str)

    # Churn & response bar chart
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Churn Rate by Segment", "Campaign Response Rate by Segment"),
    )
    fig.add_trace(
        go.Bar(x=prof_filtered["segment_label"], y=prof_filtered["churn_rate"],
               name="Churn Rate", marker_color="#EF4444"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(x=prof_filtered["segment_label"], y=prof_filtered["campaign_response_rate"],
               name="Response Rate", marker_color="#3B82F6"),
        row=1, col=2,
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(showlegend=False, height=380, margin=dict(t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)

    # Revenue and employees bubble chart
    fig2 = px.scatter(
        prof_filtered,
        x="avg_revenue", y="avg_nps",
        size="n_customers", color="segment_label",
        hover_data=["avg_tenure", "avg_email_open_rate"],
        labels={"avg_revenue": "Avg Annual Revenue ($)", "avg_nps": "Avg NPS"},
        title="Segment Revenue vs NPS (bubble = customer count)",
    )
    fig2.update_layout(height=420, margin=dict(t=40, b=20))
    st.plotly_chart(fig2, use_container_width=True)

    # Raw profile table
    with st.expander("Segment profile table"):
        display_cols = {
            "segment_label": "Segment",
            "n_customers": "# Customers",
            "avg_revenue": "Avg Revenue",
            "avg_employees": "Avg Employees",
            "avg_products": "Avg Products",
            "avg_tenure": "Avg Tenure (yrs)",
            "avg_nps": "Avg NPS",
            "churn_rate": "Churn Rate",
            "campaign_response_rate": "Response Rate",
        }
        tbl = prof_filtered[display_cols.keys()].rename(columns=display_cols)
        tbl["Avg Revenue"] = tbl["Avg Revenue"].map(lambda x: f"${x:,.0f}")
        tbl["Churn Rate"] = tbl["Churn Rate"].map(fmt_pct)
        tbl["Response Rate"] = tbl["Response Rate"].map(fmt_pct)
        st.dataframe(tbl, use_container_width=True, hide_index=True)

# ─── Tab 2 : PCA Map ──────────────────────────────────────────────────────
with tab2:
    st.subheader("Customer PCA Map (2D projection of all features)")

    # Sample for performance
    sample = df_filtered.sample(min(15_000, len(df_filtered)), random_state=42)
    sample["Segment"] = "Segment " + sample["segment"].astype(str)

    color_by = st.selectbox("Color by", ["Segment", "churned", "campaign_response"], index=0)

    fig3 = px.scatter(
        sample, x="pca_x", y="pca_y",
        color=color_by if color_by == "Segment" else sample[color_by].map({0: "No", 1: "Yes"}),
        opacity=0.4, size_max=4,
        labels={"pca_x": "PCA 1", "pca_y": "PCA 2", "color": color_by},
        title=f"Customer PCA Space — colored by {color_by}",
    )
    fig3.update_traces(marker=dict(size=3))
    fig3.update_layout(height=560, margin=dict(t=40, b=20))
    st.plotly_chart(fig3, use_container_width=True)

# ─── Tab 3 : Model Insights ───────────────────────────────────────────────
with tab3:
    st.subheader("XGBoost Model — ROC Curves")

    for target in ["churned", "campaign_response"]:
        img_path = os.path.join(DATA_DIR, f"roc_{target}.png")
        if os.path.exists(img_path):
            st.image(img_path, caption=f"ROC Curve — {target}", use_column_width=False, width=520)
        else:
            st.info(f"Train the model first: `python src/model.py`  (missing roc_{target}.png)")

    elbow_path = os.path.join(DATA_DIR, "elbow_silhouette.png")
    if os.path.exists(elbow_path):
        st.divider()
        st.subheader("Elbow & Silhouette — Cluster Count Selection")
        st.image(elbow_path, use_column_width=True)

# ─── Tab 4 : SHAP Attribution ─────────────────────────────────────────────
with tab4:
    st.subheader("SHAP Feature Attribution")
    for target in ["churned", "campaign_response"]:
        for plot_type in ["summary", "bar"]:
            img_path = os.path.join(DATA_DIR, f"shap_{plot_type}_{target}.png")
            if os.path.exists(img_path):
                st.image(img_path, use_column_width=True,
                         caption=f"SHAP {plot_type} — {target}")
            else:
                st.info(f"Train the model first: `python src/model.py`  (missing shap_{plot_type}_{target}.png)")
        st.divider()
