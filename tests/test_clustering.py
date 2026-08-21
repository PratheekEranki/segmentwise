"""
tests/test_clustering.py — Unit tests for the clustering module.
Run with: pytest tests/
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import generate_synthetic_customers
from clustering import (
    select_features,
    scale,
    fit_kmeans,
    pca_reduce,
    segment_profiles,
    CLUSTER_FEATURES,
)


@pytest.fixture(scope="module")
def small_df():
    """500-row synthetic dataset for fast tests."""
    return generate_synthetic_customers(n=500, seed=0)


def test_feature_selection(small_df):
    X = select_features(small_df)
    assert list(X.columns) == CLUSTER_FEATURES
    assert X.isnull().sum().sum() == 0


def test_scale_shape(small_df):
    X = select_features(small_df)
    X_scaled, scaler = scale(X)
    assert X_scaled.shape == X.shape
    # Mean near 0, std near 1 for each feature
    assert abs(X_scaled.mean(axis=0).max()) < 0.1
    assert abs(X_scaled.std(axis=0).mean() - 1.0) < 0.05


def test_kmeans_labels(small_df):
    X = select_features(small_df)
    X_scaled, _ = scale(X)
    km = fit_kmeans(X_scaled, k=3)
    assert km.labels_.shape[0] == len(small_df)
    assert set(km.labels_).issubset({0, 1, 2})


def test_pca_shape(small_df):
    X = select_features(small_df)
    X_scaled, _ = scale(X)
    X_pca, pca = pca_reduce(X_scaled, n_components=2)
    assert X_pca.shape == (len(small_df), 2)
    assert pca.explained_variance_ratio_.sum() > 0


def test_segment_profiles(small_df):
    X = select_features(small_df)
    X_scaled, _ = scale(X)
    km = fit_kmeans(X_scaled, k=3)
    profile = segment_profiles(small_df, km.labels_)
    assert len(profile) == 3
    assert "churn_rate" in profile.columns
    assert profile["n_customers"].sum() == len(small_df)
