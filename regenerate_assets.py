"""Regenerate the About-tab visualization assets using the app's design palette."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, precision_recall_curve
)

matplotlib.use("Agg")

# --- Palette -----------------------------------------------------------
INK = "#1B2733"
INK_SOFT = "#5B6B7A"
SLATE = "#2F4858"
GOLD = "#C9A227"
RISK_LOW = "#3F8F5C"
RISK_MED = "#D98E2B"
RISK_HIGH = "#C1473C"
GRID = "#D7DCE1"
PAPER = "#FFFFFF"

plt.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_SOFT,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "text.color": INK,
    "axes.titlecolor": INK,
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

slate_gold_cmap = LinearSegmentedColormap.from_list("slate_gold", [SLATE, "#9AA7B2", GOLD])

# --- Load data & model ---------------------------------------------------
RANDOM_STATE = 42
df = pd.read_csv("data/HR-Employee-Attrition.csv")
df = df.drop(columns=['EmployeeCount', 'StandardHours', 'Over18', 'EmployeeNumber'])
df['Attrition'] = df['Attrition'].map({'No': 0, 'Yes': 1})

X = df.drop(columns=['Attrition'])
y = df['Attrition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

model = joblib.load("models/attrition_model.pkl")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# --- 1. Attrition distribution -------------------------------------------
counts = df['Attrition'].map({0: 'Stayed', 1: 'Left'}).value_counts().reindex(['Stayed', 'Left'])

fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(counts.index, counts.values, color=[SLATE, RISK_HIGH], width=0.55)
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width()/2, v + 15, f"{v}\n({v/len(df):.0%})",
            ha='center', va='bottom', fontsize=10, color=INK)
ax.set_title("Employee outcomes in the dataset", loc='left', fontsize=12, fontweight='bold')
ax.set_ylim(0, max(counts.values) * 1.25)
ax.set_ylabel("Employees")
fig.tight_layout()
fig.savefig("assets/attrition_distribution.png", dpi=150)
plt.close(fig)

# --- 2. Feature importance -------------------------------------------------
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
importances = model.named_steps["classifier"].feature_importances_

importance_df = (
    pd.DataFrame({"feature": feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .head(12)
)
importance_df["label"] = importance_df["feature"].str.split("__").str[-1].str.replace("_", " ")
importance_df = importance_df.sort_values("importance")

colors = slate_gold_cmap(np.linspace(0.1, 0.95, len(importance_df)))

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.barh(importance_df["label"], importance_df["importance"], color=colors)
ax.set_title("What the model weighs most heavily", loc='left', fontsize=12, fontweight='bold')
ax.set_xlabel("Relative importance")
fig.tight_layout()
fig.savefig("assets/feature_importance.png", dpi=150)
plt.close(fig)

# --- 3. SHAP summary ---------------------------------------------------
X_test_transformed = model.named_steps["preprocessor"].transform(X_test)
if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()
X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=feature_names)
clean_names = [f.split("__")[-1].replace("_", " ") for f in feature_names]
X_test_display = X_test_transformed_df.copy()
X_test_display.columns = clean_names

explainer = shap.TreeExplainer(model.named_steps["classifier"])
shap_values = explainer(X_test_transformed_df)

fig = plt.figure(figsize=(7.5, 6))
shap.summary_plot(
    shap_values.values, X_test_display, show=False, max_display=12,
    cmap=slate_gold_cmap, plot_size=None,
)
fig = plt.gcf()
ax = plt.gca()
ax.set_title("How individual features push predictions", loc='left', fontsize=12, fontweight='bold')
fig.tight_layout()
fig.savefig("assets/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- 4. Model evaluation: confusion matrix, ROC, PR -----------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

cm = confusion_matrix(y_test, y_pred)
cm_cmap = LinearSegmentedColormap.from_list("paper_slate", [PAPER, SLATE])
disp = ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Left"])
disp.plot(ax=axes[0], cmap=cm_cmap, colorbar=False)
axes[0].set_title("Confusion matrix", loc='left', fontsize=11, fontweight='bold')
axes[0].grid(False)
for text in axes[0].texts:
    text.set_color(INK)

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color=SLATE, linewidth=2.2, label=f"AUC = {roc_auc:.2f}")
axes[1].plot([0, 1], [0, 1], linestyle="--", color=GRID, linewidth=1.2)
axes[1].set_xlabel("False positive rate")
axes[1].set_ylabel("True positive rate")
axes[1].set_title("ROC curve", loc='left', fontsize=11, fontweight='bold')
axes[1].legend(loc="lower right", frameon=False)

precisions, recalls, _ = precision_recall_curve(y_test, y_proba)
axes[2].plot(recalls, precisions, color=RISK_HIGH, linewidth=2.2)
axes[2].set_xlabel("Recall")
axes[2].set_ylabel("Precision")
axes[2].set_title("Precision-recall curve", loc='left', fontsize=11, fontweight='bold')

fig.tight_layout()
fig.savefig("assets/model_evaluation.png", dpi=150)
plt.close(fig)

print("Regenerated assets/*.png")
