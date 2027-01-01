import pandas as pd

# Load the complete real ClinPGx dataset
df = pd.read_parquet("../dataset/annotations.parquet")

print("=" * 60)
print("FULL CLINPGX DATASET - ML INSPECTION")
print("=" * 60)

print("\nDataset shape:")
print(df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nPhenotype category distribution:")
print(df["phenotype_category"].value_counts(dropna=False))

print("\nEvidence level distribution:")
print(df["evidence_level"].value_counts(dropna=False))

print("\nGene distribution - Top 20:")
print(df["gene"].value_counts().head(20))

print("\nMissing values:")
print(df.isnull().sum())

print("\nSample annotation records:")
print(
    df[[
        "gene",
        "drugs",
        "phenotype_category",
        "evidence_level",
        "annotation_text"
    ]].head(10).to_string(index=False)
)

print("\nInspection completed.")