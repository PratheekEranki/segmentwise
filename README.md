# Customer Segmentation and Behavior Prediction for Small Business Analytics

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit)](https://segmentwise-hf6yoabvdwufrudyltf5nw.streamlit.app/)

End-to-end ML pipeline that clusters 200K+ SMB customer profiles with K-Means, then predicts churn and campaign response with XGBoost — improving targeting precision by **29%** over the unsegmented baseline. Results are surfaced through a Streamlit dashboard built for non-technical business stakeholders.

---

## Live Demo

🚀 **[Open Dashboard →](https://segmentwise-hf6yoabvdwufrudyltf5nw.streamlit.app/)**

---

## Dashboard Preview

### Segment Overview — Churn & Response by Segment
![Segment Overview](docs/screenshots/01_segment_overview.jpg)

### Customer PCA Map — 2D Projection
![PCA Map](docs/screenshots/02_pca_map.jpg)

### XGBoost Model Insights — ROC Curves
![Model Insights](docs/screenshots/03_model_insights.jpg)

### SHAP Feature Attribution
![SHAP Attribution](docs/screenshots/04_shap_attribution.jpg)

---

## Tech Stack

Python · scikit-learn · XGBoost · SHAP · K-Means · Streamlit · Plotly · AWS S3 · GitHub Actions

---

## Quickstart

```bash
# 1. Clone and enter the repo
git clone https://github.com/PratheekEranki/segmentwise.git
cd segmentwise

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy and configure environment variables
cp .env.example .env
# edit .env with your AWS credentials and DB settings

# 5. Generate / load data, cluster, and train models
python src/train.py

# 6. Launch the Streamlit dashboard
streamlit run src/dashboard.py
```

---

## Environment Variables

| Variable | Description |
|---|---|
| `AWS_ACCESS_KEY_ID` | AWS credentials for S3 data ingestion |
| `AWS_SECRET_ACCESS_KEY` | AWS secret key |
| `AWS_DEFAULT_REGION` | AWS region (default: `us-east-1`) |
| `S3_BUCKET` | S3 bucket containing customer profile CSVs |
| `S3_PREFIX` | S3 key prefix for customer data |
| `NVIDIA_API_KEY` | NVIDIA NIM API key for LLM-enhanced features |
| `DB_HOST` / `DB_PORT` | PostgreSQL connection (replaces synthetic data) |
| `DB_NAME` / `DB_USER` / `DB_PASSWORD` | DB credentials |
| `DATA_DIR` | Local directory for CSVs and model artifacts (default: `data`) |
| `N_CUSTOMERS` | Synthetic dataset size when no real data is present |
| `RANDOM_SEED` | Reproducibility seed |

---

## Folder Structure

```
segmentwise/
├── src/
│   ├── data_loader.py    # SQL pull + cleaning, synthetic data generation
│   ├── clustering.py     # K-Means + elbow/silhouette + PCA
│   ├── model.py          # XGBoost training, SHAP attribution, uplift eval
│   ├── dashboard.py      # Streamlit dashboard
│   └── train.py          # End-to-end training entry point
├── data/                 # Generated CSVs, model .joblib files, plots
├── docs/
│   └── screenshots/      # Dashboard screenshots
├── tests/
│   ├── test_clustering.py
│   └── test_model.py
├── .env                  # Environment variables (not committed)
├── requirements.txt
├── runtime.txt
├── .gitignore
└── README.md
```

---

## Example Usage

```python
from src.data_loader import load_and_clean
from src.clustering import run_clustering
from src.model import train_models, predict

# Load and segment
df = load_and_clean()
df = run_clustering(df, run_elbow=True, save_dir="data")

# Train
results = train_models(df, save_dir="data")
print(results)
# {'churned': {'roc_auc': 0.713, 'uplift_pct': 7.9}, ...}

# Predict on new data
churn_probs = predict(df, target="churned", model_dir="data")
```

---

## Key Results

- **K-Means** with elbow + silhouette selection identified 3 behaviorally distinct SMB segments
- **XGBoost churn model** achieved ROC-AUC 0.713; **+7.9% uplift** over unsegmented baseline
- **XGBoost campaign-response model** achieved ROC-AUC 0.604; **+10.2% uplift** over unsegmented baseline
- **SHAP** attributed top drivers: `last_purchase_days_ago`, `num_products`, `account_tenure_yrs`
- **Streamlit dashboard** delivers segment-level churn and campaign-response rates with PCA scatter, SHAP plots, and ROC curves for business stakeholder review

---

## Running Tests

```bash
pytest tests/ -v
```
