"""
Attrition Risk Model - Streamlit App
=====================================
Loads a trained scikit-learn pipeline (preprocessing + XGBoost classifier) and lets
HR users score an individual employee's attrition risk (with a SHAP-based
explanation), score a batch of employees from a CSV, and review how the model
was built and evaluated.
"""

import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import xgboost as xgb

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Attrition Risk Model",
    page_icon="📈",
    layout="wide",
)

MODEL_PATH = "models/attrition_model.pkl"
FEATURE_INFO_PATH = "models/feature_info.json"

# Test-set metrics from notebooks/02_modeling.ipynb (final model)
METRICS = [
    ("0.79", "Accuracy"),
    ("0.79", "ROC-AUC"),
    ("0.40", "Precision, leavers"),
    ("0.66", "Recall, leavers"),
    ("0.50", "F1, leavers"),
]

# Design tokens
INK = "#1B2733"
INK_SOFT = "#5B6B7A"
SLATE = "#2F4858"
GOLD = "#C9A227"
RISK_LOW = "#3F8F5C"
RISK_MED = "#D98E2B"
RISK_HIGH = "#C1473C"
GRID = "#D7DCE1"

# Human-friendly labels for ordinal scale features (1-4 / 1-5 / 0-3 style columns)
ORDINAL_LABELS = {
    "Education": {1: "1 · Below college", 2: "2 · College", 3: "3 · Bachelor's",
                   4: "4 · Master's", 5: "5 · Doctorate"},
    "EnvironmentSatisfaction": {1: "1 · Low", 2: "2 · Medium", 3: "3 · High", 4: "4 · Very high"},
    "JobInvolvement": {1: "1 · Low", 2: "2 · Medium", 3: "3 · High", 4: "4 · Very high"},
    "JobSatisfaction": {1: "1 · Low", 2: "2 · Medium", 3: "3 · High", 4: "4 · Very high"},
    "RelationshipSatisfaction": {1: "1 · Low", 2: "2 · Medium", 3: "3 · High", 4: "4 · Very high"},
    "WorkLifeBalance": {1: "1 · Poor", 2: "2 · Fair", 3: "3 · Good", 4: "4 · Excellent"},
    "PerformanceRating": {1: "1 · Low", 2: "2 · Good", 3: "3 · Excellent", 4: "4 · Outstanding"},
    "JobLevel": {1: "1 · Entry", 2: "2 · Junior", 3: "3 · Mid", 4: "4 · Senior", 5: "5 · Executive"},
    "StockOptionLevel": {0: "0 · None", 1: "1 · Low", 2: "2 · Medium", 3: "3 · High"},
}

# Grouping of input features for the prediction form, with friendly labels
FEATURE_GROUPS = {
    "Demographics": [
        ("Age", "Age"),
        ("Gender", "Gender"),
        ("MaritalStatus", "Marital status"),
        ("DistanceFromHome", "Distance from home (miles)"),
        ("Education", "Education level"),
        ("EducationField", "Education field"),
    ],
    "Role": [
        ("Department", "Department"),
        ("JobRole", "Job role"),
        ("JobLevel", "Job level"),
        ("BusinessTravel", "Business travel"),
        ("OverTime", "Works overtime"),
        ("NumCompaniesWorked", "Companies worked previously"),
        ("TotalWorkingYears", "Total working years"),
    ],
    "Pay & performance": [
        ("MonthlyIncome", "Monthly income ($)"),
        ("DailyRate", "Daily rate ($)"),
        ("HourlyRate", "Hourly rate ($)"),
        ("MonthlyRate", "Monthly rate ($)"),
        ("PercentSalaryHike", "Last salary increase (%)"),
        ("StockOptionLevel", "Stock option level"),
        ("PerformanceRating", "Performance rating"),
    ],
    "Satisfaction": [
        ("EnvironmentSatisfaction", "Environment satisfaction"),
        ("JobInvolvement", "Job involvement"),
        ("JobSatisfaction", "Job satisfaction"),
        ("RelationshipSatisfaction", "Relationship satisfaction"),
        ("WorkLifeBalance", "Work-life balance"),
        ("TrainingTimesLastYear", "Training sessions last year"),
    ],
    "Tenure": [
        ("YearsAtCompany", "Years at company"),
        ("YearsInCurrentRole", "Years in current role"),
        ("YearsSinceLastPromotion", "Years since last promotion"),
        ("YearsWithCurrManager", "Years with current manager"),
    ],
}


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
def inject_css():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

        html, body, [class*="css"] {{
            font-family: 'IBM Plex Sans', sans-serif;
        }}

        .main .block-container {{
            max-width: 1080px;
            padding-top: 1.5rem;
        }}

        h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {{
            font-family: 'IBM Plex Serif', serif;
            color: {INK};
        }}

        /* Header banner */
        .app-header {{
            background: linear-gradient(135deg, {SLATE} 0%, #3D5A6E 100%);
            padding: 2.25rem 2.5rem;
            border-radius: 14px;
            margin-bottom: 1.75rem;
        }}
        .app-header .eyebrow {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.2em;
            text-transform: uppercase;
            color: {GOLD};
            margin: 0 0 0.6rem 0;
        }}
        .app-header h1 {{
            font-family: 'IBM Plex Serif', serif;
            font-weight: 600;
            font-size: 2.1rem;
            margin: 0;
            color: #FFFFFF;
            line-height: 1.2;
        }}
        .app-header p {{
            font-family: 'IBM Plex Sans', sans-serif;
            color: #C9D2D9;
            margin: 0.6rem 0 0 0;
            max-width: 620px;
            font-size: 0.95rem;
        }}

        /* Section eyebrows above form cards */
        .section-eyebrow {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: {INK_SOFT};
            margin: 1.4rem 0 0.4rem 0;
        }}

        /* Risk meter */
        .risk-meter-track {{
            position: relative;
            height: 12px;
            border-radius: 6px;
            background: linear-gradient(90deg,
                {RISK_LOW} 0%, {RISK_LOW} 30%,
                {RISK_MED} 30%, {RISK_MED} 60%,
                {RISK_HIGH} 60%, {RISK_HIGH} 100%);
            margin: 1rem 0 0.4rem 0;
        }}
        .risk-meter-marker {{
            position: absolute;
            top: -5px;
            width: 4px;
            height: 22px;
            background: {INK};
            border-radius: 2px;
            transform: translateX(-2px);
        }}
        .risk-meter-labels {{
            position: relative;
            height: 1.1rem;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.7rem;
            color: {INK_SOFT};
        }}
        .risk-meter-labels span {{ position: absolute; }}

        /* Risk chip */
        .risk-chip {{
            display: inline-block;
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
        }}
        .risk-chip.low {{ background: #E3F1E8; color: {RISK_LOW}; }}
        .risk-chip.medium {{ background: #FBEFDC; color: {RISK_MED}; }}
        .risk-chip.high {{ background: #F8E3E0; color: {RISK_HIGH}; }}

        /* Probability readout */
        .proba-value {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 2.6rem;
            font-weight: 600;
            color: {INK};
            line-height: 1;
            margin-bottom: 0.2rem;
        }}
        .proba-label {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: {INK_SOFT};
        }}

        /* Metric cards (About tab) */
        .metric-grid {{
            display: flex;
            gap: 0.85rem;
            flex-wrap: wrap;
            margin: 0.75rem 0 1.5rem 0;
        }}
        .metric-card {{
            flex: 1;
            min-width: 110px;
            background: #FFFFFF;
            border: 1px solid {GRID};
            border-radius: 10px;
            padding: 0.9rem 0.6rem;
            text-align: center;
        }}
        .metric-value {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.6rem;
            font-weight: 600;
            color: {INK};
        }}
        .metric-label {{
            font-family: 'IBM Plex Sans', sans-serif;
            font-size: 0.76rem;
            color: {INK_SOFT};
            margin-top: 0.2rem;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 1.75rem;
            border-bottom: 1px solid {GRID};
        }}
        .stTabs [data-baseweb="tab"] {{
            font-family: 'IBM Plex Sans', sans-serif;
            font-weight: 500;
            color: {INK_SOFT};
            padding-left: 0;
            padding-right: 0;
        }}
        .stTabs [aria-selected="true"] {{
            color: {INK} !important;
        }}

        /* Primary buttons */
        button[kind="primary"], button[kind="primaryFormSubmit"] {{
            background-color: {GOLD};
            color: {INK};
            border: none;
            font-weight: 600;
        }}
        button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {{
            background-color: #B8941F;
            color: {INK};
        }}

        footer {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def risk_meter_html(proba: float) -> str:
    pct = proba * 100
    return f"""
    <div class="risk-meter-track">
        <div class="risk-meter-marker" style="left: {pct:.1f}%;"></div>
    </div>
    <div class="risk-meter-labels">
        <span style="left:0%;">0</span>
        <span style="left:30%; transform: translateX(-50%);">30</span>
        <span style="left:60%; transform: translateX(-50%);">60</span>
        <span style="left:100%; transform: translateX(-100%);">100%</span>
    </div>
    """


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_feature_info():
    with open(FEATURE_INFO_PATH) as f:
        return json.load(f)


def clean_feature_name(raw_name: str) -> str:
    """Turn 'cat__OverTime_Yes' / 'num__MonthlyIncome' into readable labels."""
    name = raw_name.split("__", 1)[-1]
    name = name.replace("_", " ")
    return name


def get_risk_level(proba: float):
    if proba < 0.30:
        return "low", "Low risk"
    elif proba < 0.60:
        return "medium", "Medium risk"
    else:
        return "high", "High risk"


def render_input(key, label, feats):
    """Render the appropriate Streamlit widget for a given feature."""
    info = feats[key]
    if key in ORDINAL_LABELS:
        options = list(range(info["min"], info["max"] + 1))
        default_index = options.index(info["default"])
        return st.selectbox(
            label, options, index=default_index,
            format_func=lambda x: ORDINAL_LABELS[key].get(x, str(x)), key=key,
        )
    elif info["type"] == "numerical":
        return st.slider(label, info["min"], info["max"], info["default"], key=key)
    else:
        options = info["options"]
        default_index = options.index(info["default"])
        return st.selectbox(label, options, index=default_index, key=key)


def explain_prediction(model, input_df, top_n=8):
    """Return a small dataframe of the top SHAP-style contributions for one
    prediction, computed natively by XGBoost (no shap/numba dependency)."""
    transformed = model.named_steps["preprocessor"].transform(input_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    transformed_df = pd.DataFrame(transformed, columns=feature_names)

    booster = model.named_steps["classifier"].get_booster()
    dmatrix = xgb.DMatrix(transformed_df, feature_names=list(feature_names))
    contribs = booster.predict(dmatrix, pred_contribs=True)
    values = contribs[0, :-1]  # last column is the base value, not a feature

    contrib_df = pd.DataFrame({
        "feature": [clean_feature_name(f) for f in feature_names],
        "shap_value": values,
    })
    contrib_df["abs_value"] = contrib_df["shap_value"].abs()
    contrib_df = contrib_df.sort_values("abs_value", ascending=False).head(top_n)
    contrib_df = contrib_df.sort_values("shap_value")
    return contrib_df


def plot_shap_contributions(contrib_df):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = [RISK_HIGH if v > 0 else SLATE for v in contrib_df["shap_value"]]
    ax.barh(contrib_df["feature"], contrib_df["shap_value"], color=colors, height=0.6)
    ax.axvline(0, color=INK_SOFT, linewidth=0.8)
    ax.set_xlabel("Effect on predicted risk  (\u2190 lowers risk \u00b7 raises risk \u2192)",
                   color=INK_SOFT, fontsize=9)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.tight_layout()
    return fig


def plot_risk_distribution(risk_counts):
    fig, ax = plt.subplots(figsize=(5, 3))
    colors = [RISK_LOW, RISK_MED, RISK_HIGH]
    ax.bar(risk_counts.index, risk_counts.values, color=colors, width=0.55)
    ax.set_ylabel("Employees", color=INK_SOFT)
    ax.tick_params(colors=INK_SOFT)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(GRID)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
inject_css()

model = load_model()
feature_info = load_feature_info()
feats = feature_info["features"]
column_order = feature_info["column_order"]

st.markdown(
    """
    <div class="app-header">
        <p class="eyebrow">People analytics &middot; attrition model</p>
        <h1>Attrition Risk Model</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_batch, tab_about = st.tabs(["Score an employee", "Score a team (CSV)", "About this model"])

# ---------------------------------------------------------------------------
# Tab 1: Single prediction
# ---------------------------------------------------------------------------
with tab_predict:
    with st.form("prediction_form"):
        input_values = {}
        for group_name, group_fields in FEATURE_GROUPS.items():
            st.markdown(f'<p class="section-eyebrow">{group_name}</p>', unsafe_allow_html=True)
            with st.container(border=True):
                cols = st.columns(3)
                for i, (key, label) in enumerate(group_fields):
                    with cols[i % 3]:
                        input_values[key] = render_input(key, label, feats)

        submitted = st.form_submit_button("Calculate risk", type="primary")

    if submitted:
        input_df = pd.DataFrame([input_values])[column_order]
        proba = float(model.predict_proba(input_df)[0, 1])
        risk_class, risk_label = get_risk_level(proba)

        st.markdown('<p class="section-eyebrow">Result</p>', unsafe_allow_html=True)
        with st.container(border=True):
            col1, col2 = st.columns([1, 1.6], gap="large")
            with col1:
                st.markdown('<div class="proba-label">Predicted attrition probability</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="proba-value">{proba:.0%}</div>', unsafe_allow_html=True)
                st.markdown(f'<span class="risk-chip {risk_class}">{risk_label}</span>', unsafe_allow_html=True)
                st.markdown(risk_meter_html(proba), unsafe_allow_html=True)
                st.caption("Bands: low < 30%, medium 30-60%, high > 60%. Adjust to match your team's capacity to act on alerts.")

                if risk_class == "high":
                    st.markdown(
                        "A retention conversation focused on the factors to the "
                        "right may be worthwhile."
                    )
                elif risk_class == "medium":
                    st.markdown(
                        "Worth keeping an eye on \u2014 the factors to the right "
                        "are early signals."
                    )
                else:
                    st.markdown("Nothing in this profile stands out as a strong risk signal.")

            with col2:
                contrib_df = explain_prediction(model, input_df)
                fig = plot_shap_contributions(contrib_df)
                st.pyplot(fig, width="stretch")

# ---------------------------------------------------------------------------
# Tab 2: Batch prediction
# ---------------------------------------------------------------------------
with tab_batch:
    st.markdown(
        "Upload a CSV of employee records (same columns as the IBM HR Analytics "
        "dataset, minus `Attrition`, `EmployeeNumber`, `EmployeeCount`, "
        "`StandardHours` and `Over18`) to score everyone at once."
    )
    with st.expander("Required columns"):
        st.code(", ".join(column_order))

    uploaded_file = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Couldn't read that file: {e}")
            batch_df = None

        if batch_df is not None:
            missing_cols = [c for c in column_order if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {missing_cols}")
            else:
                model_input = batch_df[column_order]
                probas = model.predict_proba(model_input)[:, 1]

                results_df = batch_df.copy()
                results_df["Attrition_Probability"] = probas
                results_df["Risk_Level"] = [get_risk_level(p)[1] for p in probas]

                st.markdown('<p class="section-eyebrow">Results</p>', unsafe_allow_html=True)
                col1, col2 = st.columns([1.6, 1], gap="large")
                with col1:
                    st.dataframe(
                        results_df.sort_values("Attrition_Probability", ascending=False),
                        width="stretch",
                        height=320,
                    )
                    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download results as CSV",
                        data=csv_bytes,
                        file_name="attrition_predictions.csv",
                        mime="text/csv",
                    )
                with col2:
                    risk_counts = results_df["Risk_Level"].value_counts().reindex(
                        ["Low risk", "Medium risk", "High risk"]
                    ).fillna(0)
                    fig = plot_risk_distribution(risk_counts)
                    st.pyplot(fig, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3: About
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(
        """
This tool estimates the likelihood that an employee leaves the company, so HR
teams can focus retention efforts where they matter most.

The model is an **XGBoost classifier** inside a scikit-learn pipeline that scales
numeric features, one-hot encodes categorical ones, and corrects for the class
imbalance via class weighting. It was selected after comparing logistic
regression, random forest, and XGBoost with 5-fold cross-validation, then tuned
with a randomized search.
        """
    )

    st.markdown('<p class="section-eyebrow">Test set performance</p>', unsafe_allow_html=True)
    cards_html = '<div class="metric-grid">' + "".join(
        f'<div class="metric-card"><div class="metric-value">{v}</div><div class="metric-label">{l}</div></div>'
        for v, l in METRICS
    ) + "</div>"
    st.markdown(cards_html, unsafe_allow_html=True)
    st.caption(
        "The dataset is imbalanced (16% leavers), so accuracy alone is misleading. "
        "Recall on leavers \u2014 the share of actual departures the model catches "
        "\u2014 matters most for this use case."
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.image("assets/attrition_distribution.png", width="stretch")
    with col2:
        st.image("assets/model_evaluation.png", width="stretch")

    col3, col4 = st.columns(2, gap="large")
    with col3:
        st.image("assets/feature_importance.png", width="stretch")
    with col4:
        st.image("assets/shap_summary.png", width="stretch")

    st.markdown(
        """
**Reading this responsibly.** Precision on leavers is moderate (about 0.40), so
roughly six in ten employees flagged as high-risk did not actually leave in this
data. A flag is a prompt for a conversation, not a verdict. The dataset also
reflects a single company at one point in time, so the specific weightings may
not transfer directly elsewhere.
        """
    )
