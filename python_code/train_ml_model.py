import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score
)

# ==========================================================
# PHARMAGUIDE AI - ML MODEL TRAINING
# ClinPGx annotation evidence classification
# ==========================================================

print("=" * 65)
print("PHARMAGUIDE AI - MACHINE LEARNING TRAINING")
print("=" * 65)

# ----------------------------------------------------------
# 1. LOAD REAL DATA
# ----------------------------------------------------------

df = pd.read_parquet("../dataset/annotations.parquet")

print("\nOriginal dataset:", df.shape)

# ----------------------------------------------------------
# 2. CLEAN DATA
# ----------------------------------------------------------

df = df.dropna(subset=["annotation_text", "phenotype_category"])

df["annotation_text"] = df["annotation_text"].astype(str)

# Normalize categories into multiple labels
df["labels"] = df["phenotype_category"].apply(
    lambda x: [
        label.strip()
        for label in str(x).split(";")
        if label.strip()
    ]
)

# ----------------------------------------------------------
# 3. CREATE TEXT FEATURES
# ----------------------------------------------------------

for column in ["gene", "drugs", "phenotypes", "genotype"]:
    df[column] = df[column].fillna("").astype(str)

df["ml_text"] = (
    "Gene: " + df["gene"] +
    " Drugs: " + df["drugs"] +
    " Genotype: " + df["genotype"] +
    " Phenotypes: " + df["phenotypes"] +
    " Annotation: " + df["annotation_text"]
)

# Remove empty text records
df = df[df["ml_text"].str.strip() != ""]

print("Records after cleaning:", len(df))

# ----------------------------------------------------------
# 4. MULTI-LABEL ENCODING
# ----------------------------------------------------------

mlb = MultiLabelBinarizer()

Y = mlb.fit_transform(df["labels"])

print("\nCategories:")
print(list(mlb.classes_))

print("\nCategory distribution:")
for category, count in zip(
    mlb.classes_,
    Y.sum(axis=0)
):
    print(category, ":", count)

# ----------------------------------------------------------
# 5. GROUP SPLIT BY ANNOTATION TEXT
# Avoid identical annotation text in train and test
# ----------------------------------------------------------

df["group_text"] = df["annotation_text"].str.strip().str.lower()

unique_groups = df["group_text"].drop_duplicates()

train_groups, test_groups = train_test_split(
    unique_groups,
    test_size=0.20,
    random_state=42
)

train_mask = df["group_text"].isin(train_groups)
test_mask = df["group_text"].isin(test_groups)

X_train = df.loc[train_mask, "ml_text"]
X_test = df.loc[test_mask, "ml_text"]

Y_train = Y[train_mask.values]
Y_test = Y[test_mask.values]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ----------------------------------------------------------
# 6. BUILD MODEL
# ----------------------------------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=12000,
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english"
        )
    ),
    (
        "classifier",
        OneVsRestClassifier(
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            )
        )
    )
])

# ----------------------------------------------------------
# 7. TRAIN
# ----------------------------------------------------------

print("\nTraining model...")

model.fit(X_train, Y_train)

print("Training completed!")

# ----------------------------------------------------------
# 8. PREDICTION
# ----------------------------------------------------------

Y_pred = model.predict(X_test)

# ----------------------------------------------------------
# 9. EVALUATION
# ----------------------------------------------------------

print("\n" + "=" * 65)
print("MODEL EVALUATION")
print("=" * 65)

print("\nSubset Accuracy:")
print(accuracy_score(Y_test, Y_pred))

print("\nMicro F1:")
print(f1_score(
    Y_test,
    Y_pred,
    average="micro",
    zero_division=0
))

print("\nMacro F1:")
print(f1_score(
    Y_test,
    Y_pred,
    average="macro",
    zero_division=0
))

print("\nClassification Report:")
report = classification_report(
    Y_test,
    Y_pred,
    target_names=mlb.classes_,
    zero_division=0
)

print(report)

# ----------------------------------------------------------
# 10. SAVE MODEL
# ----------------------------------------------------------

os.makedirs("../ml_models", exist_ok=True)

joblib.dump(
    model,
    "../ml_models/clinpgx_evidence_classifier.pkl"
)

joblib.dump(
    mlb,
    "../ml_models/label_encoder.pkl"
)

# Save report
with open(
    "../ml_models/classification_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# Save metrics
metrics = {
    "subset_accuracy": float(accuracy_score(Y_test, Y_pred)),
    "micro_f1": float(
        f1_score(Y_test, Y_pred, average="micro", zero_division=0)
    ),
    "macro_f1": float(
        f1_score(Y_test, Y_pred, average="macro", zero_division=0)
    ),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "categories": list(mlb.classes_)
}

with open(
    "../ml_models/model_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

print("\nModel saved successfully!")
print("Location: ml_models folder")
print("\nFiles created:")
print("1. clinpgx_evidence_classifier.pkl")
print("2. label_encoder.pkl")
print("3. classification_report.txt")
print("4. model_metrics.json")

print("\nML training pipeline completed!")