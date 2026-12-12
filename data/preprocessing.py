
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. PROJECT PATHS
# ==========================================

# Main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"

# Output directories
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("FINANCIAL FRAUD DETECTION")
print("DATA PREPROCESSING")
print("=" * 50)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n[1] Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}"
    )

data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# ==========================================
# 3. VALIDATE DATASET
# ==========================================

print("\n[2] Validating dataset...")

if "Class" not in data.columns:
    raise ValueError("Class column is missing!")

if data.isnull().any().any():
    raise ValueError(
        "Missing values detected. Inspect dataset before proceeding."
    )

if not set(data["Class"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target labels found.")

if data.duplicated().any():
    print(
        "Warning:",
        data.duplicated().sum(),
        "duplicate rows detected."
    )
    print("No rows removed automatically.")

print("Dataset validation completed.")

# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

print("\n[3] Separating features and target...")

X = data.drop(columns=["Class"])
y = data["Class"]

print("Feature shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts().sort_index())

# ==========================================
# 5. TRAIN-TEST SPLIT
# ==========================================

print("\n[4] Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

# ==========================================
# 6. FEATURE SCALING
# ==========================================

print("\n[5] Scaling numerical features...")

scaler = StandardScaler()

columns_to_scale = ["Time", "Amount"]

X_train = X_train.copy()
X_test = X_test.copy()

# Fit scaler only on training data
X_train[columns_to_scale] = scaler.fit_transform(
    X_train[columns_to_scale]
)

# Apply same scaler to testing data
X_test[columns_to_scale] = scaler.transform(
    X_test[columns_to_scale]
)

print("Feature scaling completed.")

# ==========================================
# 7. SAVE PROCESSED DATA
# ==========================================

print("\n[6] Saving processed datasets...")

np.savez_compressed(
    MODEL_DIR / "processed_data.npz",
    X_train=X_train.to_numpy(dtype=np.float32),
    X_test=X_test.to_numpy(dtype=np.float32),
    y_train=y_train.to_numpy(dtype=np.int64),
    y_test=y_test.to_numpy(dtype=np.int64)
)

# ==========================================
# 8. SAVE SCALER AND FEATURE NAMES
# ==========================================

print("\n[7] Saving preprocessing objects...")

joblib.dump(
    scaler,
    MODEL_DIR / "scaler.pkl"
)

joblib.dump(
    list(X.columns),
    MODEL_DIR / "feature_names.pkl"
)

# ==========================================
# 9. FINAL VERIFICATION
# ==========================================

print("\n[8] Verifying saved files...")

files = [
    MODEL_DIR / "processed_data.npz",
    MODEL_DIR / "scaler.pkl",
    MODEL_DIR / "feature_names.pkl"
]

for file in files:
    if file.exists():
        print(f"SUCCESS: {file.name}")
    else:
        raise RuntimeError(
            f"File was not created: {file.name}"
        )

# ==========================================
# 10. COMPLETION
# ==========================================

print("\n" + "=" * 50)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("Original dataset:", data.shape)
print("Training dataset:", X_train.shape)
print("Testing dataset:", X_test.shape)
print("Total features:", X.shape[1])

print("\nAll files saved inside:")
print(MODEL_DIR)
