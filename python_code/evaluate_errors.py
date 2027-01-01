import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import classification_report

# ==========================================================
# PHARMAGUIDE AI - ERROR ANALYSIS
# Recreates the original group-based test split and evaluates
# the saved model without retraining.
# ==========================================================

DATA_PATH = "../dataset/annotations.parquet"
MODEL_PATH = "../ml_models/clinpgx_evidence_classifier.pkl"
LABEL_PATH = "../ml_models/label_encoder.pkl"
OUTPUT_DIR = "../ml_models"

print("=" * 65)
print("PHARMAGUIDE AI - ERROR ANALYSIS")
print("=" * 65)

# 1. Load dataset
df = pd.read_parquet(DATA_PATH)
df = df.dropna(subset=["annotation_text", "phenotype_category"])
df["annotation_text"] = df["annotation_text"].astype(str)

df["labels"] = df["phenotype_category"].apply(
    lambda x: [label.strip() for label in str(x).split(";") if label.strip()]
)

for column in ["gene", "drugs", "phenotypes", "genotype"]:
    df[column] = df[column].fillna("").astype(str)

df["ml_text"] = (
    "Gene: " + df["gene"] +
    " Drugs: " + df["drugs"] +
    " Genotype: " + df["genotype"] +
    " Phenotypes: " + df["phenotypes"] +
    " Annotation: " + df["annotation_text"]
)
df = df[df["ml_text"].str.strip() != ""]

# 2. Recreate original split exactly
df["group_text"] = df["annotation_text"].str.strip().str.lower()
unique_groups = df["group_text"].drop_duplicates()
train_groups, test_groups = train_test_split(
    unique_groups, test_size=0.20, random_state=42
)
test_mask = df["group_text"].isin(test_groups)
test_df = df.loc[test_mask].copy()

# 3. Load saved model and label encoder
model = joblib.load(MODEL_PATH)
mlb = joblib.load(LABEL_PATH)

Y_true = mlb.transform(test_df["labels"])
Y_pred = model.predict(test_df["ml_text"])

# 4. Print report
print("\nEvaluation report on recreated test split:\n")
print(classification_report(
    Y_true, Y_pred,
    target_names=mlb.classes_,
    zero_division=0
))

# 5. Build row-level false-positive / false-negative error file
error_rows = []
for row_index, (_, row) in enumerate(test_df.iterrows()):
    true_labels = set(mlb.classes_[Y_true[row_index] == 1])
    pred_labels = set(mlb.classes_[Y_pred[row_index] == 1])
    false_positive = sorted(pred_labels - true_labels)
    false_negative = sorted(true_labels - pred_labels)

    if false_positive or false_negative:
        error_rows.append({
            "annotation_id": row.get("annotation_id", ""),
            "gene": row.get("gene", ""),
            "drugs": row.get("drugs", ""),
            "genotype": row.get("genotype", ""),
            "true_labels": "; ".join(sorted(true_labels)),
            "predicted_labels": "; ".join(sorted(pred_labels)),
            "false_positive_labels": "; ".join(false_positive),
            "false_negative_labels": "; ".join(false_negative),
            "annotation_text": row.get("annotation_text", ""),
        })

errors_df = pd.DataFrame(error_rows)
errors_path = os.path.join(OUTPUT_DIR, "error_analysis_samples.csv")
errors_df.to_csv(errors_path, index=False, encoding="utf-8-sig")

# 6. Category-wise FP/FN counts
summary_rows = []
for i, category in enumerate(mlb.classes_):
    true_col = Y_true[:, i]
    pred_col = Y_pred[:, i]
    summary_rows.append({
        "category": category,
        "false_positives": int(((pred_col == 1) & (true_col == 0)).sum()),
        "false_negatives": int(((pred_col == 0) & (true_col == 1)).sum()),
        "true_positives": int(((pred_col == 1) & (true_col == 1)).sum()),
        "true_negatives": int(((pred_col == 0) & (true_col == 0)).sum()),
    })

summary_df = pd.DataFrame(summary_rows)
summary_path = os.path.join(OUTPUT_DIR, "error_analysis_summary.csv")
summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

print("\nError summary:")
print(summary_df.to_string(index=False))
print(f"\nMisclassified annotation samples saved to: {errors_path}")
print(f"Category error summary saved to: {summary_path}")
print(f"Total test records: {len(test_df)}")
print(f"Records with at least one error: {len(errors_df)}")
print("\nError analysis completed.")
