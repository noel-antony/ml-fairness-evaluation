import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# ============================================================
# STEP 1: LOAD CLEANED DATA
# ============================================================
df = pd.read_csv('adult_cleaned.csv')

# ============================================================
# STEP 2: RECREATE SENSITIVE COLUMN
# Female=0, Male=1 (LabelEncoder goes alphabetically)
# ============================================================
sensitive_sex = df['sex'].map({0: 'Female', 1: 'Male'})

# ============================================================
# STEP 3: SPLIT FEATURES AND TARGET
# ============================================================
X = df.drop('income', axis=1)
y = df['income']

# ============================================================
# STEP 4: TRAIN / TEST SPLIT
# ============================================================
X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sensitive_sex,
    test_size=0.2,
    random_state=42
)

# ============================================================
# STEP 5: DEFINE BOTH MODELS
# Random Forest      → doesn't need scaling
# Logistic Regression → needs scaling (StandardScaler)
#   StandardScaler converts all numbers to same scale
#   so no single column dominates the model
# ============================================================
models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model',  LogisticRegression(max_iter=2000, random_state=42))
    ])
}

# ============================================================
# STEP 6: TRAIN, EVALUATE, AND SAVE BOTH MODELS
# ============================================================
trained_models = {}

for name, model in models.items():
    print(f"\n{'='*50}")
    print(f" {name}")
    print(f"{'='*50}")

    # Train
    model.fit(X_train, y_train)
    print(f"Trained!")

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {accuracy:.2%}")

    # Detailed report
    print(classification_report(y_test, y_pred, target_names=['<=50K', '>50K']))

    # Save model to file
    filename = name.lower().replace(' ', '_') + '_model.pkl'
    joblib.dump(model, filename)
    print(f"Saved as '{filename}'")

    # Store for later use
    trained_models[name] = model

print("\nAll models trained and saved!")