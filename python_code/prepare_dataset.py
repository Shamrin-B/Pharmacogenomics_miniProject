import pandas as pd

# Load the extracted real ClinPGx annotations
df = pd.read_csv("../dataset/cyp2c19_target_drug_annotations.csv")

# Remove duplicates
df = df.drop_duplicates()

# Keep important columns
cleaned = df[
    [
        "gene",
        "genotype",
        "phenotype_category",
        "drugs",
        "annotation_text"
    ]
].copy()

# Rename columns for clarity
cleaned.columns = [
    "Gene",
    "Allele",
    "Evidence_Category",
    "Drug",
    "Evidence_Description"
]

# Save cleaned dataset
cleaned.to_csv(
    "../dataset/cleaned_pharmacogenomic_dataset.csv",
    index=False
)

# Summary
print("Dataset prepared successfully!")
print("Total records:", len(cleaned))

print("\nRecords by drug:")
print(cleaned["Drug"].value_counts())

print("\nRecords by evidence category:")
print(cleaned["Evidence_Category"].value_counts())

print("\nRecords by allele:")
print(cleaned["Allele"].value_counts())

print("\nCleaned dataset saved!")