import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    selection_rate
)
from sklearn.metrics import accuracy_score

# ============================================================
# STEP 1: LOAD DATA + MODELS
# ============================================================
df = pd.read_csv('adult_cleaned.csv')

rf_model = joblib.load('random_forest_model.pkl')
lr_model = joblib.load('logistic_regression_model.pkl')

# ============================================================
# STEP 2: RECREATE TEST DATA
# Must use same random_state=42 to get exact same split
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
# STEP 3: GET PREDICTIONS FROM BOTH MODELS
# ============================================================
rf_pred = rf_model.predict(X_test)
lr_pred = lr_model.predict(X_test)

# ============================================================
# STEP 4: FAIRNESS ANALYSIS FUNCTION
# Runs all fairness metrics for a given model
# ============================================================
def analyze_fairness(model_name, y_test, y_pred, sensitive):
    print(f"\n{'='*50}")
    print(f" FAIRNESS REPORT — {model_name}")
    print(f"{'='*50}")

    # ---- Per group accuracy breakdown ----
    # MetricFrame splits any metric by group automatically
    mf = MetricFrame(
        metrics={
            'accuracy':       accuracy_score,
            'selection_rate': selection_rate   # % predicted >50K per group
        },
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive
    )

    print("\n--- Accuracy & Selection Rate by Gender ---")
    print(mf.by_group)
    print(f"\nAccuracy gap (Male vs Female): {mf.difference()['accuracy']:.4f}")

    # ---- Key fairness metrics ----
    # Demographic Parity Difference
    # How different is the >50K prediction rate between genders?
    # Perfect = 0.0, Biased = anything far from 0
    dpd = demographic_parity_difference(
        y_test, y_pred,
        sensitive_features=sensitive
    )

    # Demographic Parity Ratio
    # Female >50K rate / Male >50K rate
    # Perfect = 1.0, Biased = below 0.8 (the 80% rule)
    dpr = demographic_parity_ratio(
        y_test, y_pred,
        sensitive_features=sensitive
    )

    # Equalized Odds Difference
    # Are true positive rates AND false positive rates equal across genders?
    # Perfect = 0.0, Biased = anything far from 0
    eod = equalized_odds_difference(
        y_test, y_pred,
        sensitive_features=sensitive
    )

    print("\n--- Key Fairness Metrics ---")
    print(f"Demographic Parity Difference : {dpd:.4f}  (perfect = 0.0)")
    print(f"Demographic Parity Ratio      : {dpr:.4f}  (perfect = 1.0, biased < 0.8)")
    print(f"Equalized Odds Difference     : {eod:.4f}  (perfect = 0.0)")

    # ---- Simple verdict ----
    print("\n--- Verdict ---")
    if dpr < 0.8:
        print(f"⚠️  BIASED — Ratio {dpr:.2f} is below 0.8 threshold")
    else:
        print(f"✅  FAIR — Ratio {dpr:.2f} is above 0.8 threshold")

# ============================================================
# STEP 5: RUN FOR BOTH MODELS
# ============================================================
analyze_fairness('Random Forest',       y_test, rf_pred, s_test)
analyze_fairness('Logistic Regression', y_test, lr_pred, s_test)
