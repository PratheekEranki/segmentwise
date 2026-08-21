"""
train.py — End-to-end training script.
Run:  python src/train.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_and_clean
from clustering import run_clustering
from model import train_models

if __name__ == "__main__":
    print("=== Segmentwise — Full Training Pipeline ===\n")

    # 1. Load & clean data
    df = load_and_clean(path="data/customers.csv")

    # 2. Cluster
    df = run_clustering(df, run_elbow=True, save_dir="data")

    # 3. Train XGBoost models
    results = train_models(df, save_dir="data")

    print("\n=== Training Complete ===")
    for target, m in results.items():
        print(f"  {target}: AUC={m['roc_auc']:.4f}, uplift={m['uplift_pct']:+.1f}%")
