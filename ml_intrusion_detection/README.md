# ML-Based Intrusion Detection System

A learning project that trains a Random Forest classifier on a labeled network-flow CSV and provides a Streamlit dashboard for predictions.

## Features
- Train/test split with stratification where possible
- Random Forest classifier
- Accuracy, precision, recall, F1-score and confusion matrix
- Upload a labeled CSV to train, or upload an unlabeled feature CSV after training
- Download predictions as CSV

## Quick start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Dataset
For meaningful results, use a publicly available flow dataset such as CIC-IDS2017. Download it from the official Canadian Institute for Cybersecurity site and read its usage notes. This app expects a CSV with a label column named `Label` (case-insensitive). It automatically removes common identifier columns and cleans numeric features.

**Important:** Dataset results are not proof of real-world detection capability. This is an educational offline classifier, not a live network sensor or production IDS. Do not upload sensitive traffic captures.

## Workflow
1. Open the app.
2. Upload a labeled CSV (must include `Label`).
3. Select the target label and train.
4. Review metrics.
5. Upload a separate CSV with the same feature columns to generate predictions.

## Project structure
- `app.py` — Streamlit interface
- `ids_model.py` — preprocessing and model training/prediction
