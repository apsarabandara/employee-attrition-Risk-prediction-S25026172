# Employee Attrition Prediction

A machine learning system that predicts whether an employee is likely to leave a company
(attrition), helping HR teams identify at-risk employees and take proactive retention action.

## Project status

- [x] Exploratory Data Analysis (`notebooks/01_eda.ipynb`)
- [x] Preprocessing, modeling & evaluation (`notebooks/02_modeling.ipynb`)
- [x] Model interpretability (feature importance & SHAP)
- [x] Streamlit app (`app.py`)
- [ ] Deployment on Streamlit Community Cloud
- [ ] Technical report

## Dataset

[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
— 1,470 employee records with 35 attributes (demographics, job role, compensation,
satisfaction scores, tenure) and a binary target `Attrition` (Yes/No).

The CSV is included in `data/HR-Employee-Attrition.csv`.

## Project structure

```
employee-attrition-prediction/
├── .streamlit/
│   └── config.toml            # app theme
├── app.py                       # Streamlit app
├── assets/                       # charts used in the app's "About" tab
├── data/
│   └── HR-Employee-Attrition.csv
├── models/
│   ├── attrition_model.pkl     # trained pipeline (preprocessing + XGBoost)
│   └── feature_info.json       # feature metadata used to build the app's form
├── notebooks/
│   ├── 01_eda.ipynb             # exploratory data analysis
│   └── 02_modeling.ipynb        # preprocessing, modeling, evaluation, SHAP
├── regenerate_assets.py         # regenerates the About-tab charts from the saved model
├── requirements.txt
└── README.md
```

## Setup & running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the printed local URL (typically `http://localhost:8501`). The app has three
tabs:

- **Score an employee** — fill in a profile and get a predicted attrition
  probability, risk level, and a SHAP-based breakdown of the top contributing
  factors.
- **Score a team (CSV)** — upload a CSV of multiple employees and download the
  scored results.
- **About this model** — dataset, model, and evaluation summary.

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (including `app.py`, `models/`, `assets/`,
   `data/`, `notebooks/`, `.streamlit/`, `requirements.txt`).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing
   at this repo, branch, and `app.py` as the main file.
3. Streamlit Cloud installs `requirements.txt` automatically and hosts the app at
   a public URL.

## Model summary

An XGBoost classifier inside a scikit-learn pipeline (scaling + one-hot encoding +
class-weighting for imbalance), selected after comparing Logistic Regression,
Random Forest, and XGBoost with 5-fold cross-validation and tuned with
`RandomizedSearchCV`.

| Metric | Value |
|---|---|
| Accuracy | 0.79 |
| ROC-AUC | 0.79 |
| Precision (leavers) | 0.40 |
| Recall (leavers) | 0.66 |
| F1 (leavers) | 0.50 |

## Key findings

- The dataset is imbalanced: ~84% of employees stayed, ~16% left.
- The strongest predictors of attrition are working overtime, job level, stock
  option level, tenure (years at company / with current manager), age, and
  monthly income.
- Recall on leavers (0.66) is prioritized over precision, since missing an
  at-risk employee is usually costlier than a false alarm.

See `notebooks/01_eda.ipynb` and `notebooks/02_modeling.ipynb` for the full
analysis.
