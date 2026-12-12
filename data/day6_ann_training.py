
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import AUC


# ==========================================================
# DAY 6 - ANN FINANCIAL FRAUD DETECTION
# ==========================================================

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = MODEL_DIR / "day5_processed_data.npz"

MODEL_PATH = MODEL_DIR / "ann_fraud_model.keras"
THRESHOLD_PATH = MODEL_DIR / "ann_threshold.json"

print("=" * 60)
print("DAY 6 - ANN FRAUD DETECTION")
print("=" * 60)


# ==========================================================
# 1. LOAD DAY 5 PROCESSED DATA
# ==========================================================

print("\n[1] Loading processed dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Processed dataset not found: {DATA_PATH}\n"
        "Run data/day5_preprocessing.py first."
    )

data = np.load(DATA_PATH)

print("Available dataset keys:", list(data.files))


def get_array(data, possible_names):
    """Find an array using one of the supported key names."""

    for name in possible_names:
        if name in data.files:
            return data[name]

    raise KeyError(
        f"Could not find any of these keys: {possible_names}\n"
        f"Available keys: {list(data.files)}"
    )


# Load training, validation and test features
X_train = get_array(
    data,
    ["X_train", "x_train", "train_features"]
)

X_val = get_array(
    data,
    ["X_val", "X_valid", "x_val", "X_validation",
     "validation_features"]
)

X_test = get_array(
    data,
    ["X_test", "x_test", "test_features"]
)

# Load target labels
y_train = get_array(
    data,
    ["y_train", "Y_train", "train_labels"]
)

y_val = get_array(
    data,
    ["y_val", "y_valid", "Y_val", "y_validation",
     "validation_labels"]
)

y_test = get_array(
    data,
    ["y_test", "Y_test", "test_labels"]
)

# Convert to suitable formats
X_train = np.asarray(X_train, dtype=np.float32)
X_val = np.asarray(X_val, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

y_train = np.asarray(y_train).reshape(-1).astype(np.int32)
y_val = np.asarray(y_val).reshape(-1).astype(np.int32)
y_test = np.asarray(y_test).reshape(-1).astype(np.int32)

# Validate dimensions
if not (
    X_train.shape[1] == X_val.shape[1] == X_test.shape[1]
):
    raise ValueError("Feature counts do not match.")

if not (
    len(X_train) == len(y_train)
    and len(X_val) == len(y_val)
    and len(X_test) == len(y_test)
):
    raise ValueError("Feature and label counts do not match.")

if not np.isfinite(X_train).all():
    raise ValueError("Training features contain invalid values.")

if not np.isfinite(X_val).all():
    raise ValueError("Validation features contain invalid values.")

if not np.isfinite(X_test).all():
    raise ValueError("Test features contain invalid values.")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

print("\nTraining fraud records:", int(y_train.sum()))
print("Validation fraud records:", int(y_val.sum()))
print("Testing fraud records:", int(y_test.sum()))


# ==========================================================
# 2. CALCULATE CLASS WEIGHTS
# ==========================================================

print("\n[2] Calculating class weights...")

classes = np.unique(y_train)

if len(classes) != 2 or not np.array_equal(classes, [0, 1]):
    raise ValueError(
        "Training data must contain both classes: 0 and 1."
    )

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(label): float(weight)
    for label, weight in zip(classes, weights)
}

print("Class weights:", class_weights)


# ==========================================================
# 3. BUILD ANN MODEL
# ==========================================================

print("\n[3] Building ANN architecture...")

model = Sequential([
    Input(shape=(X_train.shape[1],)),

    Dense(64, activation="relu"),
    Dropout(0.30),

    Dense(32, activation="relu"),
    Dropout(0.20),

    Dense(16, activation="relu"),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        AUC(curve="PR", name="pr_auc")
    ]
)

model.summary()


# ==========================================================
# 4. TRAIN ANN MODEL
# ==========================================================

print("\n[4] Training ANN model...")

early_stopping = EarlyStopping(
    monitor="val_pr_auc",
    mode="max",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=30,
    batch_size=2048,

    class_weight=class_weights,

    callbacks=[early_stopping],

    verbose=1
)

print("\nANN training completed!")


# ==========================================================
# 5. SAVE TRAINING HISTORY
# ==========================================================

history_df = pd.DataFrame(history.history)

history_df.insert(
    0,
    "Epoch",
    range(1, len(history_df) + 1)
)

history_path = REPORT_DIR / "ann_training_history.csv"

history_df.to_csv(history_path, index=False)

print("Training history saved:", history_path)


# ==========================================================
# 6. SELECT OPTIMAL FRAUD THRESHOLD
# ==========================================================

print("\n[5] Selecting threshold using validation data...")

val_probabilities = model.predict(
    X_val,
    verbose=0
).ravel()

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, val_probabilities)
)

# precision and recall contain one extra final value
precision_values = precision_values[:-1]
recall_values = recall_values[:-1]

f1_values = (
    2 * precision_values * recall_values
    / (precision_values + recall_values + 1e-10)
)

comparison_df = pd.DataFrame({
    "Threshold": thresholds,
    "Precision": precision_values,
    "Recall": recall_values,
    "F1_Score": f1_values
})

# Prefer thresholds with at least 90% precision
eligible = comparison_df[
    comparison_df["Precision"] >= 0.90
]

if not eligible.empty:

    best_row = eligible.loc[
        eligible["Recall"].idxmax()
    ]

    selection_rule = (
        "Highest recall with validation precision >= 90%"
    )

else:

    best_row = comparison_df.loc[
        comparison_df["F1_Score"].idxmax()
    ]

    selection_rule = (
        "Highest F1 because precision target was not reached"
    )

best_threshold = float(best_row["Threshold"])

print("\nSelected ANN threshold:", round(best_threshold, 4))
print("Selection rule:", selection_rule)
print("Validation precision:", round(best_row["Precision"], 4))
print("Validation recall:", round(best_row["Recall"], 4))
print("Validation F1:", round(best_row["F1_Score"], 4))

# Save threshold comparison
threshold_report_path = (
    REPORT_DIR / "ann_threshold_comparison.csv"
)

comparison_df.to_csv(
    threshold_report_path,
    index=False
)

# Save threshold as JSON
threshold_info = {
    "model": "Artificial Neural Network",
    "threshold": best_threshold,
    "selection_rule": selection_rule,
    "validation_precision": float(best_row["Precision"]),
    "validation_recall": float(best_row["Recall"]),
    "validation_f1": float(best_row["F1_Score"])
}

with open(THRESHOLD_PATH, "w") as file:
    json.dump(threshold_info, file, indent=4)

print("Threshold saved:", THRESHOLD_PATH)


# ==========================================================
# 7. EVALUATE ANN ON TEST DATA
# ==========================================================

print("\n[6] Evaluating ANN on test dataset...")

test_probabilities = model.predict(
    X_test,
    verbose=0
).ravel()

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

average_precision = average_precision_score(
    y_test,
    test_probabilities
)

cm = confusion_matrix(
    y_test,
    test_predictions
)

print("\nANN TEST RESULTS")
print("-" * 50)

print("Threshold:", round(best_threshold, 4))
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("Average Precision:", round(average_precision, 4))

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)


# ==========================================================
# 8. SAVE FINAL METRICS
# ==========================================================

metrics = {
    "Model": "Artificial Neural Network",
    "Threshold": best_threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "Average_Precision": average_precision
}

metrics_df = pd.DataFrame([metrics])

metrics_path = REPORT_DIR / "ann_final_metrics.csv"

metrics_df.to_csv(
    metrics_path,
    index=False
)

# Save confusion matrix
cm_df = pd.DataFrame(
    cm,
    index=["Actual Benign", "Actual Fraud"],
    columns=["Predicted Benign", "Predicted Fraud"]
)

cm_path = REPORT_DIR / "ann_confusion_matrix.csv"

cm_df.to_csv(cm_path)

print("\nFinal metrics saved:", metrics_path)
print("Confusion matrix saved:", cm_path)


# ==========================================================
# 9. SAVE TRAINED ANN MODEL
# ==========================================================

print("\n[7] Saving ANN model...")

model.save(MODEL_PATH)

print("\n" + "=" * 60)
print("DAY 6 ANN TRAINING COMPLETED!")
print("=" * 60)

print("\nSaved files:")
print("1.", MODEL_PATH.name)
print("2.", THRESHOLD_PATH.name)
print("3.", threshold_report_path.name)
print("4.", metrics_path.name)
print("5.", history_path.name)
print("6.", cm_path.name)

print("\nAll files are saved in the project models/reports folders.")
