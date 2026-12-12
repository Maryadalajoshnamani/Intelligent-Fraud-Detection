
import numpy as np
import joblib

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "models" / "processed_data.npz"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

print("=" * 55)
print("INTELLIGENT FINANCIAL FRAUD DETECTION")
print("MODEL TRAINING")
print("=" * 55)

# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

print("\n[1] Loading processed data...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Processed dataset not found. Run preprocessing.py first."
    )

data = np.load(DATA_PATH)

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ==========================================
# 3. DEFINE MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

results = []

# ==========================================
# 4. TRAIN AND EVALUATE MODELS
# ==========================================

for name, model in models.items():

    print("\n" + "=" * 55)
    print("TRAINING:", name)
    print("=" * 55)

    model.fit(X_train, y_train)

    # Predict class labels
    predictions = model.predict(X_test)

    # Predict fraud probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    # Display results
    print("\nACCURACY:", round(accuracy, 4))
    print("PRECISION:", round(precision, 4))
    print("RECALL:", round(recall, 4))
    print("F1 SCORE:", round(f1, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, predictions))

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Save model
    model_filename = (
        name.lower().replace(" ", "_") + ".pkl"
    )

    joblib.dump(
        model,
        MODEL_DIR / model_filename
    )

    print("Model saved:", model_filename)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "PR_AUC": pr_auc
    })

# ==========================================
# 5. COMPARE MODELS
# ==========================================

print("\n" + "=" * 55)
print("MODEL COMPARISON")
print("=" * 55)

import pandas as pd

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

# ==========================================
# 6. SELECT BASELINE MODEL
# ==========================================

best_model_name = results_df.sort_values(
    by="PR_AUC",
    ascending=False
).iloc[0]["Model"]

print("\nBEST BASELINE BY PR-AUC:", best_model_name)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
