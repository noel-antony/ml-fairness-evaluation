import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from fairlearn.metrics import (
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    MetricFrame,
    selection_rate
)
from fairlearn.postprocessing import ThresholdOptimizer

# ============================================================
# STEP 1: LOAD DATA + MODELS
# ============================================================
df = pd.read_csv('adult_cleaned.csv')

rf_model = joblib.load('random_forest_model.pkl')
lr_model = joblib.load('logistic_regression_model.pkl')

# ============================================================
# STEP 2: RECREATE EXACT SAME SPLIT
# random_state=42 ensures same data as before
# ============================================================
sensitive_sex = df['sex'].map({0: 'Female', 1: 'Male'})

X = df.drop('income', axis=1)
y = df['income']

X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sensitive_sex,
    test_size=0.2,
    random_state=42
)

# ============================================================
# STEP 3: HELPER FUNCTION — print fairness metrics cleanly
# Reused for both before and after comparisons
# ============================================================
def print_fairness(model_name, y_test, y_pred, sensitive):
    mf = MetricFrame(
        metrics={
            'accuracy':       accuracy_score,
            'selection_rate': selection_rate
        },
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive
    )

    dpd = demographic_parity_difference(y_test, y_pred, sensitive_features=sensitive)
    dpr = demographic_parity_ratio(y_test, y_pred,      sensitive_features=sensitive)
    eod = equalized_odds_difference(y_test, y_pred,     sensitive_features=sensitive)

    print(f"\n  Selection Rate by Gender:")
    print(mf.by_group[['selection_rate']].to_string())
    print(f"\n  Demographic Parity Difference : {dpd:.4f}  (perfect = 0.0)")
    print(f"  Demographic Parity Ratio      : {dpr:.4f}  (perfect = 1.0, biased < 0.8)")
    print(f"  Equalized Odds Difference     : {eod:.4f}  (perfect = 0.0)")
    print(f"  Overall Accuracy              : {accuracy_score(y_test, y_pred):.2%}")

# ============================================================
# STEP 4: APPLY THRESHOLDOPTIMIZER TO BOTH MODELS
# ThresholdOptimizer finds best thresholds per gender group
# to satisfy a fairness constraint
# constraint = "equalized_odds" means:
#   equalize both TPR and FPR across genders
# ============================================================
mitigated_models = {}

for name, model in [('Random Forest', rf_model), ('Logistic Regression', lr_model)]:
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")

    # --- BEFORE ---
    print("\n  [BEFORE MITIGATION]")
    y_pred_before = model.predict(X_test)
    print_fairness(name, y_test, y_pred_before, s_test)

    # --- APPLY FIX ---
    # ThresholdOptimizer wraps the existing model
    # predict_method='predict_proba' uses probability scores
    # to find the best threshold per group
    mitigated = ThresholdOptimizer(
        estimator=model,
        constraints="equalized_odds",
        predict_method='predict_proba',
        objective="balanced_accuracy_score"
    )
    mitigated.fit(X_train, y_train, sensitive_features=s_train)

    # --- AFTER ---
    print("\n  [AFTER MITIGATION]")
    y_pred_after = mitigated.predict(X_test, sensitive_features=s_test)
    print_fairness(name, y_test, y_pred_after, s_test)

    # Save mitigated model
    filename = f"mitigated_{name.lower().replace(' ', '_')}.pkl"
    joblib.dump(mitigated, filename)
    print(f"\n  Saved as '{filename}'")

    mitigated_models[name] = mitigated

print("\n\nAll mitigated models saved!")