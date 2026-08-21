"""
clustering.py — K-Means customer segmentation with elbow method for cluster selection.
Outputs cluster labels and PCA-reduced coordinates for visualization.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

CLUSTER_FEATURES = [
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
]

K_RANGE = range(2, 11)   # evaluate 2–10 clusters
OPTIMAL_K = 5            # overridden by elbow/silhouette if run_elbow=True
MIN_K = 3                # never select fewer than 3 clusters


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the clustering features, dropping targets."""
    return df[CLUSTER_FEATURES].copy()


def scale(X: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Standardise features; return scaled array and fitted scaler."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def elbow_and_silhouette(X_scaled: np.ndarray, save_dir: str = "data") -> int:
    """
    Compute inertia (elbow) and silhouette scores for K in K_RANGE.
    Saves a diagnostic plot and returns the K with the best silhouette score.
    """
    inertias, sil_scores = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels, sample_size=5_000, random_state=42))
        print(f"  k={k}  inertia={km.inertia_:.0f}  silhouette={sil_scores[-1]:.4f}")

    best_k = max(MIN_K, list(K_RANGE)[int(np.argmax(sil_scores))])
    print(f"[clustering] Best k by silhouette: {best_k} (min enforced: {MIN_K})")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(list(K_RANGE), inertias, "o-", color="#1f77b4")
    ax1.set_title("Elbow Curve")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia")

    ax2.plot(list(K_RANGE), sil_scores, "o-", color="#ff7f0e")
    ax2.axvline(best_k, linestyle="--", color="gray", alpha=0.7, label=f"Best k={best_k}")
    ax2.set_title("Silhouette Score")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.legend()

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, "elbow_silhouette.png"), dpi=150)
    plt.close(fig)
    print(f"[clustering] Elbow/silhouette plot saved to {save_dir}/elbow_silhouette.png")

    return best_k


def fit_kmeans(X_scaled: np.ndarray, k: int) -> KMeans:
    """Fit final K-Means model with chosen k."""
    km = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=500)
    km.fit(X_scaled)
    print(f"[clustering] Fitted K-Means with k={k}, inertia={km.inertia_:.0f}")
    return km


def pca_reduce(X_scaled: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, PCA]:
    """Reduce to 2D with PCA for scatter plot visualization."""
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_.sum()
    print(f"[clustering] PCA {n_components}D explains {explained:.1%} of variance")
    return X_pca, pca


def segment_profiles(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Return per-segment mean statistics for all numeric columns."""
    df = df.copy()
    df["segment"] = labels
    profile = df.groupby("segment").agg(
        n_customers=("segment", "count"),
        avg_revenue=("annual_revenue", "mean"),
        avg_employees=("num_employees", "mean"),
        avg_products=("num_products", "mean"),
        avg_tenure=("account_tenure_yrs", "mean"),
        avg_nps=("nps_score", "mean"),
        avg_email_open_rate=("email_open_rate", "mean"),
        avg_last_purchase_days=("last_purchase_days_ago", "mean"),
        churn_rate=("churned", "mean"),
        campaign_response_rate=("campaign_response", "mean"),
    ).reset_index()
    return profile


def run_clustering(df: pd.DataFrame, run_elbow: bool = True, save_dir: str = "data") -> pd.DataFrame:
    """
    End-to-end clustering pipeline.
    Returns df with 'segment' and 'pca_x', 'pca_y' columns added.
    """
    X = select_features(df)
    X_scaled, _ = scale(X)

    if run_elbow:
        k = elbow_and_silhouette(X_scaled, save_dir=save_dir)
    else:
        k = OPTIMAL_K

    km = fit_kmeans(X_scaled, k)
    X_pca, _ = pca_reduce(X_scaled)

    df = df.copy()
    df["segment"] = km.labels_
    df["pca_x"] = X_pca[:, 0]
    df["pca_y"] = X_pca[:, 1]

    profile = segment_profiles(df, km.labels_)
    print("\n[clustering] Segment profiles:")
    print(profile.to_string(index=False))

    os.makedirs(save_dir, exist_ok=True)
    profile.to_csv(os.path.join(save_dir, "segment_profiles.csv"), index=False)
    df.to_csv(os.path.join(save_dir, "customers_segmented.csv"), index=False)
    print(f"[clustering] Saved segmented data and profiles to {save_dir}/")

    return df


if __name__ == "__main__":
    from data_loader import load_and_clean
    df = load_and_clean()
    df_seg = run_clustering(df, run_elbow=True, save_dir="data")
    print(df_seg[["customer_id", "segment", "pca_x", "pca_y"]].head())
