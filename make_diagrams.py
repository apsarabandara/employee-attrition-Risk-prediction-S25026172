import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = "#1B2733"
INK_SOFT = "#5B6B7A"
SLATE = "#2F4858"
GOLD = "#C9A227"
PAPER = "#FFFFFF"
GRID = "#D7DCE1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
})


def box(ax, x, y, w, h, title, subtitle, color):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                           linewidth=1.4, edgecolor=color, facecolor="#FFFFFF")
    ax.add_patch(rect)
    ax.text(x + w/2, y + h*0.62, title, ha='center', va='center',
            fontsize=11, fontweight='bold', color=INK)
    ax.text(x + w/2, y + h*0.28, subtitle, ha='center', va='center',
            fontsize=8.5, color=INK_SOFT, wrap=True)


def arrow(ax, x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>',
                                  mutation_scale=14, linewidth=1.4, color=INK_SOFT))


# ---------------------------------------------------------------------------
# Diagram 1: End-to-end development pipeline
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 3.2))
ax.set_xlim(0, 13)
ax.set_ylim(0, 3.2)
ax.axis("off")

steps = [
    ("Raw data", "1,470 rows\n35 columns (CSV)", SLATE),
    ("Clean & encode", "Drop 4 unused columns\nAttrition \u2192 0 / 1", SLATE),
    ("Train / test split", "80% / 20%\nstratified on target", SLATE),
    ("Preprocessing", "Scale numeric +\none-hot encode categorical", SLATE),
    ("Model training\n& tuning", "Logistic Regression, Random\nForest, XGBoost + search", GOLD),
    ("Saved pipeline", "attrition_model.pkl\n+ feature_info.json", SLATE),
    ("Streamlit app", "Score, explain (SHAP),\nbatch-score, deploy", SLATE),
]

w, h, gap = 1.55, 1.7, 0.27
x = 0.1
y = 0.75
for i, (title, subtitle, color) in enumerate(steps):
    box(ax, x, y, w, h, title, subtitle, color)
    if i < len(steps) - 1:
        arrow(ax, x + w, x + w + gap, y + h/2)
    x += w + gap

fig.tight_layout()
fig.savefig("report_assets/pipeline_diagram.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Diagram 2: App inference flow
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 2.6))
ax.set_xlim(0, 11)
ax.set_ylim(0, 2.6)
ax.axis("off")

steps2 = [
    ("Employee profile", "Form input or\nuploaded CSV row", SLATE),
    ("Saved pipeline", "Scaling + encoding\n+ XGBoost classifier", GOLD),
    ("Risk score", "Attrition\nprobability (0-1)", SLATE),
    ("Risk band &\nSHAP explanation", "Low / Medium / High +\ntop contributing factors", SLATE),
    ("Streamlit UI", "Risk meter, chart,\ndownloadable results", SLATE),
]

w, h, gap = 1.85, 1.5, 0.35
x = 0.15
y = 0.55
for i, (title, subtitle, color) in enumerate(steps2):
    box(ax, x, y, w, h, title, subtitle, color)
    if i < len(steps2) - 1:
        arrow(ax, x + w, x + w + gap, y + h/2)
    x += w + gap

fig.tight_layout()
fig.savefig("report_assets/app_flow_diagram.png", dpi=160, bbox_inches="tight")
plt.close(fig)

print("Diagrams saved.")
