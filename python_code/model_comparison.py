import os
import json
import pandas as pd

# =====================================================
# 1. PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(BASE_DIR, "..", "ml_models")

OUTPUT_DIR = os.path.join(ML_DIR, "model_comparison")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# 2. METRIC FILES
# =====================================================

experiments = {
    "Baseline Model": os.path.join(
        ML_DIR, "baseline_backup", "model_metrics.json"
    ),
    "Experiment 2 - Improved TF-IDF": os.path.join(
        ML_DIR, "experiment_2", "metrics.json"
    ),
    "Experiment 3 - Threshold Optimization": os.path.join(
        ML_DIR, "experiment_3", "optimized_metrics.json"
    )
}

# =====================================================
# 3. LOAD METRICS
# =====================================================

results = []

for model_name, file_path in experiments.items():

    print(f"\nReading: {model_name}")

    if not os.path.exists(file_path):
        print("File not found:", file_path)
        continue

    with open(file_path, "r") as file:
        data = json.load(file)

    # Experiment 3 format
    if "optimized_threshold_metrics" in data:
        metrics = data["optimized_threshold_metrics"]

        subset_accuracy = metrics.get("Subset Accuracy")
        micro_f1 = metrics.get("Micro F1")
        macro_f1 = metrics.get("Macro F1")
        weighted_f1 = metrics.get("Weighted F1")

    # Baseline and Experiment 2 format
    else:
        subset_accuracy = data.get("subset_accuracy")
        micro_f1 = data.get("micro_f1")
        macro_f1 = data.get("macro_f1")
        weighted_f1 = data.get("weighted_f1")

    results.append({
        "Model": model_name,
        "Subset Accuracy": subset_accuracy,
        "Micro F1": micro_f1,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })
# =====================================================
# 4. CREATE COMPARISON TABLE
# =====================================================

comparison_df = pd.DataFrame(results)

if comparison_df.empty:
    print("\nNo metric files could be loaded.")
    exit()

comparison_df = comparison_df.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n" + "=" * 70)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 70)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# =====================================================
# 5. SAVE CSV
# =====================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "model_comparison.csv"
)

comparison_df.to_csv(csv_path, index=False)

# =====================================================
# 6. SAVE TEXT REPORT
# =====================================================

report_path = os.path.join(
    OUTPUT_DIR,
    "model_comparison_report.txt"
)

with open(report_path, "w") as file:

    file.write("MODEL PERFORMANCE COMPARISON\n")
    file.write("=" * 70 + "\n\n")

    file.write(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    file.write("\n\n")

    best_model = comparison_df.iloc[0]

    file.write("MODEL SELECTED BASED ON MACRO F1\n")
    file.write("-" * 70 + "\n")
    file.write(f"Model: {best_model['Model']}\n")
    file.write(
        f"Macro F1: {best_model['Macro F1']:.4f}\n"
    )

# =====================================================
# 7. IDENTIFY BEST MODEL
# =====================================================

best_model = comparison_df.iloc[0]

print("\n" + "=" * 70)
print("BEST MODEL BASED ON MACRO F1")
print("=" * 70)

print("Model:", best_model["Model"])
print("Macro F1:", round(best_model["Macro F1"], 4))

print("\nFiles saved successfully:")
print(csv_path)
print(report_path)

print("\nModel comparison completed.")