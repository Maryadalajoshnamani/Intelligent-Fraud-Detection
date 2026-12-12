
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("DAY 5 - FRAUD DETECTION PREPROCESSING")
print("=" * 55)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n[1] Loading dataset...")

data = pd.read_csv(DATA_PATH)

print("Original dataset shape:", data.shape)

# Check required target column
if "Class" not in data.columns:
    raise ValueError("Class column is missing!")

if data.isnull().sum().sum() > 0:
    raise ValueError("Dataset contains missing values. Inspect them before proceeding.")

# ==========================================
# 3. DUPLICATE AUDIT
# ==========================================

print("\n[2] Checking duplicate records...")

original_count = len(data)

duplicate_count = int(data.duplicated().sum())

print("Exact duplicate records:", duplicate_count)

# Save duplicate audit information
duplicate_audit = pd.DataFrame({
    "Metric": [
        "Original records",
        "Exact duplicates found",
        "Records after removal"
    ],
    "Value": [
        original_count,
        duplicate_count,
        original_count - duplicate_count
    ]
})

# Remove exact duplicate rows
data = data.drop_duplicates().reset_index(drop=True)

print("Records after duplicate removal:", len(data))

print("Remaining duplicates:", data.duplicated().sum())

duplicate_audit.to_csv(
    REPORT_DIR / "duplicate_audit.csv",
    index=False
)

# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

print("\n[3] Separating features and target...")

X = data.drop(columns=["Class"])
y = data["Class"]

print("Feature shape:", X.shape)
print("Target shape:", y.shape)

print("\nClass distribution:")
print(y.value_counts())

# ==========================================
# 5. TRAINING AND TEMPORARY SPLIT
# ==========================================

print("\n[4] Splitting dataset...")

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# ==========================================
# 6. VALIDATION AND TEST SPLIT
# ==========================================

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset split completed!")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nValidation class distribution:")
print(y_val.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

# ==========================================
# 7. FEATURE SCALING
# ==========================================

print("\n[5] Scaling Time and Amount...")

columns_to_scale = ["Time", "Amount"]

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

scaler = StandardScaler()

# Fit scaler only on training data
X_train[columns_to_scale] = scaler.fit_transform(
    X_train[columns_to_scale]
)

# Transform validation and test data
X_val[columns_to_scale] = scaler.transform(
    X_val[columns_to_scale]
)

X_test[columns_to_scale] = scaler.transform(
    X_test[columns_to_scale]
)

print("Feature scaling completed!")

# ==========================================
# 8. SAVE PROCESSED DATA
# ==========================================

print("\n[6] Saving processed datasets...")

np.savez_compressed(
    MODEL_DIR / "day5_processed_data.npz",

    X_train=X_train.to_numpy(dtype=np.float32),
    X_val=X_val.to_numpy(dtype=np.float32),
    X_test=X_test.to_numpy(dtype=np.float32),

    y_train=y_train.to_numpy(dtype=np.int64),
    y_val=y_val.to_numpy(dtype=np.int64),
    y_test=y_test.to_numpy(dtype=np.int64)
)

# ==========================================
# 9. SAVE SCALER AND FEATURE NAMES
# ==========================================

joblib.dump(
    scaler,
    MODEL_DIR / "day5_scaler.pkl"
)

joblib.dump(
    list(X.columns),
    MODEL_DIR / "day5_feature_names.pkl"
)

# ==========================================
# 10. COMPLETION
# ==========================================

print("\n" + "=" * 55)
print("DAY 5 PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("Original records:", original_count)
print("Duplicates removed:", duplicate_count)
print("Final records:", len(data))

print("\nSaved files:")
print("1. day5_processed_data.npz")
print("2. day5_scaler.pkl")
print("3. day5_feature_names.pkl")
print("4. duplicate_audit.csv")
