import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit

# =========================================================
# 1. PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "..", "dataset", "annotations.parquet"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "..", "ml_models", "experiment_3"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "..", "ml_models", "experiment_3", "final_error_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("FINAL ERROR ANALYSIS - EXPERIMENT 3")
print("=" * 60)

# =========================================================
# 2. LOAD DATA AND MODEL
# =========================================================

df = pd.read_parquet(DATA_PATH)
df = df.dropna(subset=["phenotype_category"]).reset_index(drop=True)

model = joblib.load(
    os.path.join(MODEL_DIR, "threshold_model.pkl")
)

vectorizer = joblib.load(
    os.path.join(MODEL_DIR, "threshold_vectorizer.pkl")
)

mlb = joblib.load(
    os.path.join(MODEL_DIR, "label_encoder.pkl")
)

thresholds = joblib.load(
    os.path.join(MODEL_DIR, "thresholds.pkl")
)

classes = mlb.classes_

print("\nDataset loaded:", len(df))
print("Categories:", list(classes))

# =========================================================
# 3. PREPARE LABELS
# =========================================================

def parse_labels(value):
    if pd.isna(value):
        return []

    return [
        label.strip()
        for label in str(value).split(";")
        if label.strip()
    ]

labels = df["phenotype_category"].apply(parse_labels)

Y = mlb.transform(labels)

# =========================================================
# 4. PREPARE TEXT FEATURES
# =========================================================

text_columns = [
    "gene",
    "drugs",
    "genotype",
    "phenotypes",
    "annotation_text"
]

for column in text_columns:
    if column not in df.columns:
        df[column] = ""

df[text_columns] = df[text_columns].fillna("")

df["ml_text"] = (
    df["gene"].astype(str) + " " +
    df["drugs"].astype(str) + " " +
    df["genotype"].astype(str) + " " +
    df["phenotypes"].astype(str) + " " +
    df["annotation_text"].astype(str)
)

X_text = df["ml_text"].values

# =========================================================
# 5. RECREATE EXPERIMENT 3 TEST SPLIT
# =========================================================

groups = (
    df["annotation_text"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
    .values
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X_text, Y, groups)
)

X_test = X_text[test_idx]
Y_test = Y[test_idx]

test_df = df.iloc[test_idx].copy().reset_index(drop=True)

print("\nTest records:", len(test_idx))

# =========================================================
# 6. PREDICTIONS
# =========================================================

X_test_tfidf = vectorizer.transform(X_test)

probabilities = model.predict_proba(X_test_tfidf)

predictions = (
    probabilities >= thresholds
).astype(int)

# =========================================================
# 7. ERROR ANALYSIS
# =========================================================

summary_rows = []
sample_rows = []

for i, category in enumerate(classes):

    y_true = Y_test[:, i]
    y_pred = predictions[:, i]

    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    TN = int(np.sum((y_true == 0) & (y_pred == 0)))
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = TP / (TP + FP) if (TP + FP) else 0
    recall = TP / (TP + FN) if (TP + FN) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0
    )

    summary_rows.append({
        "Category": category,
        "FP": FP,
        "FN": FN,
        "TP": TP,
        "TN": TN,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "Threshold": float(thresholds[i])
    })

    # Collect false positive and false negative samples
    error_indices = np.where(
        (y_true != y_pred)
    )[0]

    for idx in error_indices:

        error_type = (
            "False Positive"
            if y_pred[idx] == 1
            else "False Negative"
        )

        sample_rows.append({
            "Category": category,
            "Error_Type": error_type,
            "True_Labels": ";".join(
                labels.iloc[test_idx[idx]]
            ),
            "Predicted_Labels": ";".join(
                classes[predictions[idx] == 1]
            ),
            "Prediction_Score": round(
                float(probabilities[idx, i]), 4
            ),
            "Threshold": float(thresholds[i]),
            "Gene": test_df.iloc[idx].get("gene", ""),
            "Drug": test_df.iloc[idx].get("drugs", ""),
            "Genotype": test_df.iloc[idx].get("genotype", ""),
            "Phenotype": test_df.iloc[idx].get("phenotypes", ""),
            "Annotation": test_df.iloc[idx].get("annotation_text", "")
        })

# =========================================================
# 8. SAVE RESULTS
# =========================================================

summary_df = pd.DataFrame(summary_rows)
samples_df = pd.DataFrame(sample_rows)

summary_path = os.path.join(
    OUTPUT_DIR, "final_error_summary.csv"
)

samples_path = os.path.join(
    OUTPUT_DIR, "final_error_samples.csv"
)

summary_df.to_csv(summary_path, index=False)
samples_df.to_csv(samples_path, index=False)

# =========================================================
# 9. DISPLAY RESULTS
# =========================================================

print("\n" + "=" * 60)
print("FINAL ERROR SUMMARY")
print("=" * 60)

print(summary_df.to_string(index=False))

print("\nTotal test records:", len(test_idx))
print("Total error instances:", len(samples_df))

print("\nErrors by category:")

if not samples_df.empty:
    print(
        samples_df.groupby(
            ["Category", "Error_Type"]
        ).size().to_string()
    )

print("\nSaved files:")
print(summary_path)
print(samples_path)

print("\nFinal error analysis completed.")