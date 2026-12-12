
import numpy as np
import pandas as pd
import joblib
import json

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "models" / "day5_processed_data.npz"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("DAY 5 - FRAUD DETECTION THRESHOLD OPTIMIZATION")
print("=" * 60)

# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

print("\n[1] Loading processed data...")

data = np.load(DATA_PATH)

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

# ==========================================
# 3. TRAIN RANDOM FOREST
# ==========================================

print("\n[2] Training Random Forest model...")

model = RandomForestClassifier(
    n_estimators=150,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed!")

# ==========================================
# 4. VALIDATION PREDICTIONS
# ==========================================

print("\n[3] Calculating validation probabilities...")

val_probabilities = model.predict_proba(X_val)[:, 1]

# ==========================================
# 5. THRESHOLD OPTIMIZATION
# ==========================================

print("\n[4] Testing classification thresholds...")

thresholds = np.arange(0.05, 0.96, 0.01)

threshold_results = []

MIN_PRECISION = 0.90

for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

results_df = pd.DataFrame(threshold_results)

# Select highest recall among thresholds
# that satisfy the precision requirement.

eligible = results_df[
    results_df["Precision"] >= MIN_PRECISION
]

if not eligible.empty:

    best_row = eligible.sort_values(
        by=["Recall", "F1_Score"],
        ascending=False
    ).iloc[0]

    selection_rule = (
        "Highest recall with validation precision >= 90%"
    )

else:

    best_row = results_df.sort_values(
        by=["F1_Score", "Precision"],
        ascending=False
    ).iloc[0]

    selection_rule = (
        "Highest F1 because precision target was not reached"
    )

best_threshold = float(best_row["Threshold"])

print("\nSELECTED THRESHOLD:", best_threshold)
print("Selection rule:", selection_rule)

print("\nVALIDATION PERFORMANCE")

print("Precision:", round(best_row["Precision"], 4))
print("Recall:", round(best_row["Recall"], 4))
print("F1 Score:", round(best_row["F1_Score"], 4))

# Save threshold comparison
results_df.to_csv(
    REPORT_DIR / "threshold_comparison.csv",
    index=False
)

# ==========================================
# 6. FINAL TEST EVALUATION
# ==========================================

print("\n[5] Evaluating final test dataset...")

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

pr_auc = average_precision_score(
    y_test,
    test_probabilities
)

print("\nFINAL TEST RESULTS")

print("Threshold:", best_threshold)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("Average Precision:", round(pr_auc, 4))

print("\nCONFUSION MATRIX")

print(confusion_matrix(y_test, test_predictions))

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# ==========================================
# 7. SAVE MODEL
# ==========================================

print("\n[6] Saving optimized model...")

joblib.dump(
    model,
    MODEL_DIR / "random_forest_optimized.pkl"
)

# Save threshold
with open(
    MODEL_DIR / "fraud_threshold.json",
    "w"
) as file:

    json.dump({
        "threshold": best_threshold,
        "selection_rule": selection_rule,
        "minimum_validation_precision": MIN_PRECISION
    }, file, indent=4)

# ==========================================
# 8. SAVE FINAL METRICS
# ==========================================

final_metrics = pd.DataFrame([{
    "Model": "Random Forest",
    "Threshold": best_threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "Average_Precision": pr_auc
}])

final_metrics.to_csv(
    REPORT_DIR / "day5_final_metrics.csv",
    index=False
)

print("\n" + "=" * 60)
print("DAY 5 COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nSaved files:")
print("1. random_forest_optimized.pkl")
print("2. fraud_threshold.json")
print("3. threshold_comparison.csv")
print("4. day5_final_metrics.csv")
