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
from sklearn.metrics import classification_report, accuracy_score, f1_score

# ==========================================================
# PHARMAGUIDE AI - IMPROVED MODEL EXPERIMENT
# ==========================================================

print("=" * 65)
print("PHARMAGUIDE AI - MODEL 2 EXPERIMENT")
print("=" * 65)

# 1. Load dataset
df = pd.read_parquet("../dataset/annotations.parquet")

df = df.dropna(subset=["annotation_text", "phenotype_category"])
df["annotation_text"] = df["annotation_text"].astype(str)

# 2. Process labels
df["labels"] = df["phenotype_category"].apply(
    lambda x: [label.strip() for label in str(x).split(";") if label.strip()]
)

# 3. Prepare text columns
for column in ["gene", "drugs", "phenotypes", "genotype"]:
    df[column] = df[column].fillna("").astype(str)

# 4. Construct text input
df["ml_text"] = (
    "Gene: " + df["gene"] +
    " Drugs: " + df["drugs"] +
    " Genotype: " + df["genotype"] +
    " Phenotypes: " + df["phenotypes"] +
    " Annotation: " + df["annotation_text"]
)

df = df[df["ml_text"].str.strip() != ""]

# 5. Encode labels
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df["labels"])

# 6. Group split (same baseline strategy)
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

# 7. Improved TF-IDF model
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.90,
            sublinear_tf=True,
            stop_words="english"
        )
    ),
    (
        "classifier",
        OneVsRestClassifier(
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                C=0.8
            )
        )
    )
])

# 8. Train
print("\nTraining improved model...")
model.fit(X_train, Y_train)

# 9. Predict
Y_pred = model.predict(X_test)

# 10. Evaluate
subset_accuracy = accuracy_score(Y_test, Y_pred)
micro_f1 = f1_score(Y_test, Y_pred, average="micro", zero_division=0)
macro_f1 = f1_score(Y_test, Y_pred, average="macro", zero_division=0)

report = classification_report(
    Y_test,
    Y_pred,
    target_names=mlb.classes_,
    zero_division=0
)

print("\nSubset Accuracy:", subset_accuracy)
print("Micro F1:", micro_f1)
print("Macro F1:", macro_f1)
print("\nClassification Report:\n")
print(report)

# 11. Save experimental model separately
os.makedirs("../ml_models/experiment_2", exist_ok=True)

joblib.dump(model, "../ml_models/experiment_2/improved_model.pkl")
joblib.dump(mlb, "../ml_models/experiment_2/label_encoder.pkl")

metrics = {
    "subset_accuracy": float(subset_accuracy),
    "micro_f1": float(micro_f1),
    "macro_f1": float(macro_f1),
    "categories": list(mlb.classes_),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test))
}

with open("../ml_models/experiment_2/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open("../ml_models/experiment_2/classification_report.txt", "w") as f:
    f.write(report)

print("\nModel 2 saved in ml_models/experiment_2")
print("Experiment completed!")