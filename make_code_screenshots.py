from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import ImageFormatter
from pygments.styles import get_style_by_name

style = get_style_by_name("monokai")

snippets = {

"preprocessing": '''# Build one preprocessing step for both numeric and categorical columns
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"),
         categorical_cols),
    ]
)
''',

"model_comparison": '''# scale_pos_weight balances the ~84/16 class split for XGBoost
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(
        n_estimators=200, scale_pos_weight=scale_pos_weight,
        eval_metric="logloss", random_state=RANDOM_STATE),
}

for name, model in models.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", model)])
    scores = cross_validate(pipe, X_train, y_train, cv=cv,
        scoring=["roc_auc", "f1", "precision", "recall"], n_jobs=-1)
''',

"tuning": '''param_dist = {
    "classifier__n_estimators": [100, 200, 300, 400],
    "classifier__max_depth": [2, 3, 4, 5, 6],
    "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "classifier__subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "classifier__colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
}

search = RandomizedSearchCV(
    xgb_pipe, param_distributions=param_dist, n_iter=40,
    scoring="roc_auc", cv=cv, random_state=RANDOM_STATE, n_jobs=-1)
search.fit(X_train, y_train)
# Best CV ROC-AUC: 0.824
''',

"smote_compare": '''# Re-use the tuned hyperparameters, add SMOTE inside the training folds only
smote_pipe = ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("classifier", XGBClassifier(**best_params, eval_metric="logloss",
                                  random_state=RANDOM_STATE)),
])
smote_pipe.fit(X_train, y_train)
# Class weighting: F1 = 0.496, Recall = 0.66
# SMOTE oversampling: F1 = 0.457, Recall = 0.34
''',

"streamlit_predict": '''input_df = pd.DataFrame([input_values])[column_order]
proba = float(model.predict_proba(input_df)[0, 1])
risk_class, risk_label = get_risk_level(proba)

# SHAP explanation for this one prediction
contrib_df = explain_prediction(model, explainer, input_df)
fig = plot_shap_contributions(contrib_df)
st.pyplot(fig, width="stretch")
''',

}

for name, code in snippets.items():
    formatter = ImageFormatter(
        style=style,
        line_numbers=False,
        font_size=20,
        image_pad=14,
        line_pad=6,
    )
    out_path = f"report_assets/code_{name}.png"
    with open(out_path, "wb") as f:
        highlight(code, PythonLexer(), formatter, outfile=f)
    print("wrote", out_path)
