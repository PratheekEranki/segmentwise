"""
tests/test_model.py — Unit tests for the XGBoost model module.
Run with: pytest tests/
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import generate_synthetic_customers
from clustering import run_clustering
from model import _split, train_models, MODEL_FEATURES, TARGETS


@pytest.fixture(scope="module")
def segmented_df():
    df = generate_synthetic_customers(n=2_000, seed=1)
    df = run_clustering(df, run_elbow=False, save_dir="/tmp/segmentwise_test_data")
    return df


def test_model_features_present(segmented_df):
    for col in MODEL_FEATURES:
        assert col in segmented_df.columns, f"Missing feature: {col}"


def test_split_stratification(segmented_df):
    for target in TARGETS:
        X_tr, X_te, y_tr, y_te = _split(segmented_df, target)
        # Test set should be ~20%
        total = len(X_tr) + len(X_te)
        assert abs(len(X_te) / total - 0.20) < 0.02


def test_train_returns_metrics(segmented_df, tmp_path):
    results = train_models(segmented_df, save_dir=str(tmp_path))
    for target in TARGETS:
        assert target in results
        assert "roc_auc" in results[target]
        assert results[target]["roc_auc"] > 0.5, "AUC should beat random"


def test_model_files_saved(segmented_df, tmp_path):
    train_models(segmented_df, save_dir=str(tmp_path))
    for target in TARGETS:
        assert (tmp_path / f"model_{target}.joblib").exists()
