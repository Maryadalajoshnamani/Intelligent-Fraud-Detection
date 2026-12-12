
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# DAY 7: MODEL COMPARISON
# Intelligent Financial Fraud Detection
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("INTELLIGENT FINANCIAL FRAUD DETECTION")
print("DAY 7 - MODEL PERFORMANCE COMPARISON")
print("=" * 65)

# ==========================================
# 1. MODEL PERFORMANCE RESULTS
# ==========================================

# Day 4: Original dataset split
# Day 5 and Day 6: Same duplicate-free test split

results = [
    {
        "Model": "Logistic Regression",
        "Evaluation": "Day 4 - Original split",
        "Accuracy": 0.9755,
        "Precision": 0.0610,
        "Recall": 0.9184,
        "F1_Score": 0.1144,
        "Average_Precision": 0.7159
    },
    {
        "Model": "Random Forest",
        "Evaluation": "Day 4 - Original split",
        "Accuracy": 0.9995,
        "Precision": 0.9605,
        "Recall": 0.7449,
        "F1_Score": 0.8391,
        "Average_Precision": 0.8558
    },
    {
        "Model": "Optimized Random Forest",
        "Evaluation": "Day 5 - Shared test split",
        "Accuracy": 0.9994,
        "Precision": 0.8462,
        "Recall": 0.7746,
        "F1_Score": 0.8088,
        "Average_Precision": 0.7900
    },
    {
        "Model": "Artificial Neural Network",
        "Evaluation": "Day 6 - Shared test split",
        "Accuracy": 0.9991,
        "Precision": 0.7123,
        "Recall": 0.7324,
        "F1_Score": 0.7222,
        "Average_Precision": 0.6659
    }
]

df = pd.DataFrame(results)

# ==========================================
# 2. DISPLAY RESULTS
# ==========================================

print("\nMODEL PERFORMANCE TABLE")
print("-" * 65)

print(df.to_string(index=False))

# ==========================================
# 3. SAVE COMPARISON CSV
# ==========================================

csv_file = REPORT_DIR / "all_model_comparison.csv"

df.to_csv(csv_file, index=False)

print("\nCSV report saved successfully!")
print(csv_file)

# ==========================================
# 4. CREATE INDIVIDUAL COMPARISON CHARTS
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "Average_Precision"
]

for metric in metrics:

    plt.figure(figsize=(11, 6))

    plt.bar(df["Model"], df[metric])

    plt.title("Fraud Detection Model Comparison - " + metric)
    plt.xlabel("Models")
    plt.ylabel(metric)

    plt.ylim(0, 1.05)

    plt.xticks(rotation=20, ha="right")

    plt.tight_layout()

    chart_file = REPORT_DIR / (metric.lower() + "_comparison.png")

    plt.savefig(chart_file, dpi=300)

    plt.close()

    print("Chart saved:", chart_file.name)

# ==========================================
# 5. FAIR COMPARISON: DAY 5 VS DAY 6
# ==========================================

print("\nDAY 5 VS DAY 6")
print("-" * 65)

shared_results = df[
    df["Evaluation"].str.contains("Shared test split")
]

print(
    shared_results[
        [
            "Model",
            "Precision",
            "Recall",
            "F1_Score",
            "Average_Precision"
        ]
    ].to_string(index=False)
)

# ==========================================
# 6. IDENTIFY BEST MODEL
# ==========================================

best_model = shared_results.loc[
    shared_results["F1_Score"].idxmax()
]

print("\nBEST MODEL ON SHARED TEST DATA")
print("-" * 65)

print("Model:", best_model["Model"])
print("Accuracy:", best_model["Accuracy"])
print("Precision:", best_model["Precision"])
print("Recall:", best_model["Recall"])
print("F1 Score:", best_model["F1_Score"])
print("Average Precision:", best_model["Average_Precision"])

# ==========================================
# 7. COMPLETION
# ==========================================

print("\n" + "=" * 65)
print("DAY 7 MODEL COMPARISON COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nAll output files are saved in the reports folder.")
