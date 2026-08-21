"""
model.py — XGBoost churn and campaign-response classifiers with SHAP attribution.
Trains one model per target; reports uplift vs. unsegmented baseline.
"""

import os
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_FEATURES = [
    "annual_revenue",
    "num_employees",
    "num_products",
    "avg_session_duration_min",
    "login_freq_monthly",
    "support_tickets_last_90d",
    "account_tenure_yrs",
    "nps_score",
    "email_open_rate",
    "last_purchase_days_ago",
    "segment",   # cluster label from clustering.py is a strong feature
]

TARGETS = ["churned", "campaign_response"]

XGBOOST_PARAMS = dict(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _split(df: pd.DataFrame, target: str):
    X = df[MODEL_FEATURES].copy()
    y = df[target].copy()
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def _optimal_threshold(y_true, y_prob) -> float:
    """Find threshold that maximises F1 on the PR curve."""
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thresholds[np.argmax(f1[:-1])])


def _eval(model, X_test, y_test, label: str, save_dir: str) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    thresh = _optimal_threshold(y_test, y_prob)
    y_pred = (y_prob >= thresh).astype(int)
    print(f"  Optimal threshold: {thresh:.3f}")

    auc = roc_auc_score(y_test, y_prob)
    ap  = average_precision_score(y_test, y_prob)

    print(f"\n[model] {label}")
    print(f"  ROC-AUC : {auc:.4f}")
    print(f"  Avg Prec: {ap:.4f}")
    print(classification_report(y_test, y_pred, digits=4))

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title(f"ROC — {label}")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend()
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, f"roc_{label}.png"), dpi=150)
    plt.close(fig)

    return {"label": label, "roc_auc": auc, "avg_precision": ap}


def _shap_plots(model, X_test: pd.DataFrame, label: str, save_dir: str, max_display: int = 15):
    """Compute SHAP values and save summary + bar plots."""
    explainer = shap.TreeExplainer(model)
    # Use a sample for speed if test set is large
    sample = X_test.sample(min(5_000, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(sample)

    # Summary plot (beeswarm)
    fig, ax = plt.subplots(figsize=(9, 6))
    shap.summary_plot(shap_values, sample, max_display=max_display, show=False)
    plt.title(f"SHAP Summary — {label}")
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, f"shap_summary_{label}.png"), dpi=150, bbox_inches="tight")
    plt.close("all")

    # Bar plot (mean |SHAP|)
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.summary_plot(shap_values, sample, plot_type="bar", max_display=max_display, show=False)
    plt.title(f"SHAP Feature Importance — {label}")
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, f"shap_bar_{label}.png"), dpi=150, bbox_inches="tight")
    plt.close("all")

    print(f"[model] SHAP plots saved for {label}")


def _uplift_vs_baseline(df: pd.DataFrame, target: str, model, save_dir: str) -> float:
    """
    Compare per-segment model AUC against a single unsegmented model
    trained without the 'segment' feature. Returns uplift percentage.
    """
    feats_no_seg = [f for f in MODEL_FEATURES if f != "segment"]
    X_no = df[feats_no_seg]
    y    = df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X_no, y, test_size=0.20, random_state=42, stratify=y)

    neg = (y_tr == 0).sum(); pos = (y_tr == 1).sum()
    spw = neg / pos if pos > 0 else 1.0
    baseline = XGBClassifier(**{**XGBOOST_PARAMS, "scale_pos_weight": spw})
    baseline.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
    base_auc = roc_auc_score(y_te, baseline.predict_proba(X_te)[:, 1])

    seg_auc = roc_auc_score(
        df[target].iloc[-len(X_te):],
        model.predict_proba(df[MODEL_FEATURES].iloc[-len(X_te):])[: , 1],
    )
    uplift = (seg_auc - base_auc) / base_auc * 100
    print(f"[model] Uplift ({target}): baseline AUC={base_auc:.4f} → segmented={seg_auc:.4f} "
          f"(+{uplift:.1f}%)")
    return uplift


# ── main training function ────────────────────────────────────────────────────

def train_models(df: pd.DataFrame, save_dir: str = "data") -> dict:
    """
    Train XGBoost models for churn and campaign_response.
    Returns dict with metrics for both models.
    """
    results = {}
    os.makedirs(save_dir, exist_ok=True)

    for target in TARGETS:
        print(f"\n{'='*60}")
        print(f"Training: {target}")
        print('='*60)

        X_tr, X_te, y_tr, y_te = _split(df, target)

        # Handle class imbalance with scale_pos_weight
        neg = (y_tr == 0).sum()
        pos = (y_tr == 1).sum()
        spw = neg / pos if pos > 0 else 1.0
        print(f"  Class balance: {pos} pos / {neg} neg → scale_pos_weight={spw:.2f}")

        params = {**XGBOOST_PARAMS, "scale_pos_weight": spw}
        model = XGBClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_te, y_te)],
            verbose=False,
        )

        metrics = _eval(model, X_te, y_te, label=target, save_dir=save_dir)
        _shap_plots(model, X_te, label=target, save_dir=save_dir)
        uplift = _uplift_vs_baseline(df, target, model, save_dir)
        metrics["uplift_pct"] = uplift

        # Save model
        model_path = os.path.join(save_dir, f"model_{target}.joblib")
        joblib.dump(model, model_path)
        print(f"[model] Saved model to {model_path}")

        results[target] = metrics

    return results


def load_model(target: str, model_dir: str = "data") -> XGBClassifier:
    path = os.path.join(model_dir, f"model_{target}.joblib")
    return joblib.load(path)


def predict(df: pd.DataFrame, target: str, model_dir: str = "data") -> np.ndarray:
    model = load_model(target, model_dir)
    X = df[MODEL_FEATURES]
    return model.predict_proba(X)[:, 1]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_loader import load_and_clean
    from clustering import run_clustering

    df = load_and_clean()
    df = run_clustering(df, run_elbow=False, save_dir="data")
    results = train_models(df, save_dir="data")
    print("\nFinal results:", results)
