import os
import re
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# ==========================================================
# 1. PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "..", "dataset", "annotations.parquet"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "..", "ml_models", "experiment_3"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("THRESHOLD OPTIMIZATION EXPERIMENT")
print("=" * 60)

# ==========================================================
# 2. LOAD DATA
# ==========================================================

df = pd.read_parquet(DATA_PATH)

df = df.dropna(subset=["phenotype_category"])

print("\nDataset loaded successfully")
print("Total records:", len(df))

# ==========================================================
# 3. PREPARE LABELS
# ==========================================================

def parse_labels(value):
    if pd.isna(value):
        return []
    return [
        label.strip()
        for label in str(value).split(";")
        if label.strip()
    ]

labels = df["phenotype_category"].apply(parse_labels)

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(labels)

classes = mlb.classes_

print("\nLabels:", list(classes))

# ==========================================================
# 4. PREPARE TEXT FEATURES
# ==========================================================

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

# ==========================================================
# 5. CREATE GROUPS
# ==========================================================

groups = (
    df["annotation_text"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
    .values
)

# ==========================================================
# 6. ORIGINAL TRAIN / TEST SPLIT
# ==========================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X_text, Y, groups)
)

X_train = X_text[train_idx]
Y_train = Y[train_idx]
groups_train = groups[train_idx]

X_test = X_text[test_idx]
Y_test = Y[test_idx]

print("\nOriginal split recreated")
print("Training records:", len(train_idx))
print("Testing records:", len(test_idx))

# ==========================================================
# 7. GENERATE OUT-OF-FOLD VALIDATION PREDICTIONS
# ==========================================================

print("\nGenerating validation predictions...")
print("Using 5-fold group-based cross-validation")

unique_groups = np.unique(groups_train)

n_splits = min(5, len(unique_groups))

if n_splits < 2:
    raise ValueError("Not enough groups for cross-validation.")

cv = GroupKFold(n_splits=n_splits)

oof_probabilities = np.zeros(
    (len(X_train), len(classes))
)

for fold, (fold_train_idx, fold_valid_idx) in enumerate(
    cv.split(X_train, Y_train, groups_train),
    start=1
):

    print(f"\nFold {fold}/{n_splits}")

    X_fold_train = X_train[fold_train_idx]
    Y_fold_train = Y_train[fold_train_idx]

    X_fold_valid = X_train[fold_valid_idx]

    # TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=12000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english"
    )

    X_fold_train_tfidf = vectorizer.fit_transform(
        X_fold_train
    )

    X_fold_valid_tfidf = vectorizer.transform(
        X_fold_valid
    )

    # Model
    model = OneVsRestClassifier(
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    )

    model.fit(
        X_fold_train_tfidf,
        Y_fold_train
    )

    # Out-of-fold probabilities
    probabilities = model.predict_proba(
        X_fold_valid_tfidf
    )

    oof_probabilities[fold_valid_idx] = probabilities

    print("Fold completed")

# ==========================================================
# 8. OPTIMIZE EACH LABEL'S THRESHOLD
# ==========================================================

print("\nOptimizing thresholds...")

threshold_values = np.arange(
    0.10, 0.91, 0.05
)

optimized_thresholds = []
threshold_results = []

for label_index, label_name in enumerate(classes):

    true_values = Y_train[:, label_index]
    predicted_scores = oof_probabilities[:, label_index]

    best_threshold = 0.50
    best_f1 = -1

    for threshold in threshold_values:

        predictions = (
            predicted_scores >= threshold
        ).astype(int)

        current_f1 = f1_score(
            true_values,
            predictions,
            zero_division=0
        )

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = threshold

    optimized_thresholds.append(best_threshold)

    threshold_results.append({
        "Category": label_name,
        "Default_Threshold": 0.50,
        "Optimized_Threshold": round(
            float(best_threshold), 3
        ),
        "Validation_F1": round(
            float(best_f1), 4
        )
    })

    print(
        f"{label_name}: "
        f"Threshold = {best_threshold:.2f}, "
        f"Validation F1 = {best_f1:.4f}"
    )

optimized_thresholds = np.array(
    optimized_thresholds
)

threshold_df = pd.DataFrame(
    threshold_results
)

threshold_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "optimized_thresholds.csv"
    ),
    index=False
)

# ==========================================================
# 9. TRAIN FINAL MODEL USING FULL ORIGINAL TRAINING SET
# ==========================================================

print("\nTraining final model on original training set...")

final_vectorizer = TfidfVectorizer(
    max_features=12000,
    ngram_range=(1, 2),
    min_df=2,
    stop_words="english"
)

X_train_tfidf = final_vectorizer.fit_transform(
    X_train
)

X_test_tfidf = final_vectorizer.transform(
    X_test
)

final_model = OneVsRestClassifier(
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )
)

final_model.fit(
    X_train_tfidf,
    Y_train
)

# ==========================================================
# 10. TEST PREDICTIONS
# ==========================================================

print("\nEvaluating on original test set...")

test_probabilities = final_model.predict_proba(
    X_test_tfidf
)

# Default threshold predictions
default_predictions = (
    test_probabilities >= 0.50
).astype(int)

# Optimized threshold predictions
optimized_predictions = (
    test_probabilities >= optimized_thresholds
).astype(int)

# ==========================================================
# 11. CALCULATE METRICS
# ==========================================================


def calculate_metrics(y_true, y_pred):

    return {
        "Subset Accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "Micro F1": float(
            f1_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0
            )
        ),
        "Macro F1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "Weighted F1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        )
    }

default_metrics = calculate_metrics(
    Y_test,
    default_predictions
)

optimized_metrics = calculate_metrics(
    Y_test,
    optimized_predictions
)

comparison = pd.DataFrame({
    "Metric": list(default_metrics.keys()),
    "Default_Threshold_0.50": list(
        default_metrics.values()
    ),
    "Optimized_Thresholds": list(
        optimized_metrics.values()
    )
})

comparison["Difference"] = (
    comparison["Optimized_Thresholds"] -
    comparison["Default_Threshold_0.50"]
)

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print("\nDefault thresholds (0.50):")
print(default_metrics)

print("\nOptimized thresholds:")
print(optimized_metrics)

print("\nComparison:")
print(comparison.to_string(index=False))

# ==========================================================
# 12. CLASSIFICATION REPORT
# ==========================================================

optimized_report = classification_report(
    Y_test,
    optimized_predictions,
    target_names=classes,
    zero_division=0
)

print("\nOptimized Classification Report:")
print(optimized_report)

# ==========================================================
# 13. SAVE RESULTS
# ==========================================================

comparison.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "threshold_comparison.csv"
    ),
    index=False
)

with open(
    os.path.join(
        OUTPUT_DIR,
        "optimized_metrics.json"
    ),
    "w"
) as file:

    json.dump(
        {
            "default_threshold_metrics": default_metrics,
            "optimized_threshold_metrics": optimized_metrics
        },
        file,
        indent=4
    )

with open(
    os.path.join(
        OUTPUT_DIR,
        "classification_report.txt"
    ),
    "w"
) as file:

    file.write(optimized_report)

# Save final optimized model
joblib.dump(
    final_model,
    os.path.join(
        OUTPUT_DIR,
        "threshold_model.pkl"
    )
)

joblib.dump(
    final_vectorizer,
    os.path.join(
        OUTPUT_DIR,
        "threshold_vectorizer.pkl"
    )
)

joblib.dump(
    mlb,
    os.path.join(
        OUTPUT_DIR,
        "label_encoder.pkl"
    )
)

joblib.dump(
    optimized_thresholds,
    os.path.join(
        OUTPUT_DIR,
        "thresholds.pkl"
    )
)

print("\n" + "=" * 60)
print("EXPERIMENT 3 COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nFiles saved in:")
print(OUTPUT_DIR)

print("\nSaved files:")
print("- optimized_thresholds.csv")
print("- threshold_comparison.csv")
print("- optimized_metrics.json")
print("- classification_report.txt")
print("- threshold_model.pkl")
print("- threshold_vectorizer.pkl")
print("- label_encoder.pkl")
print("- thresholds.pkl")

print("\nExperiment completed.")