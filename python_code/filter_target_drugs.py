import pandas as pd

df = pd.read_parquet("../dataset/annotations.parquet")

# Filter citalopram records
citalopram = df[
    df["drugs"].fillna("").str.contains("citalopram", case=False)
]

# Filter escitalopram records
escitalopram = df[
    df["drugs"].fillna("").str.contains("escitalopram", case=False)
]

# Filter CYP2C19 records
cyp2c19 = df[
    df["gene"].fillna("").str.contains("CYP2C19", case=False)
]

# Target drug + CYP2C19 intersection
target_cyp2c19 = df[
    df["gene"].fillna("").str.contains("CYP2C19", case=False)
    &
    df["drugs"].fillna("").str.contains(
        "citalopram|escitalopram",
        case=False
    )
]

print("\n===== CITALOPRAM =====")
print("Records:", len(citalopram))
print(citalopram[[
    "gene", "rsid", "genotype", "evidence_level",
    "phenotype_category", "drugs", "annotation_text"
]].to_string(index=False))

print("\n===== ESCITALOPRAM =====")
print("Records:", len(escitalopram))
print(escitalopram[[
    "gene", "rsid", "genotype", "evidence_level",
    "phenotype_category", "drugs", "annotation_text"
]].to_string(index=False))

print("\n===== CYP2C19 + OUR TARGET DRUGS =====")
print("Records:", len(target_cyp2c19))
print(target_cyp2c19[[
    "gene", "rsid", "genotype", "evidence_level",
    "phenotype_category", "drugs", "annotation_text"
]].to_string(index=False))

# Save extracted files
citalopram.to_csv(
    "../dataset/citalopram_annotations.csv",
    index=False
)

escitalopram.to_csv(
    "../dataset/escitalopram_annotations.csv",
    index=False
)

target_cyp2c19.to_csv(
    "../dataset/cyp2c19_target_drug_annotations.csv",
    index=False
)

print("\nAll filtered files saved successfully!")
