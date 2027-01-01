import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("../dataset/cleaned_pharmacogenomic_dataset.csv")

os.makedirs("../graphs", exist_ok=True)

# Graph 1: Drug annotation distribution
plt.figure(figsize=(8, 5))
df["Drug"].value_counts().plot(kind="bar")
plt.title("CYP2C19 Pharmacogenomic Annotations by Drug")
plt.xlabel("Drug")
plt.ylabel("Number of Annotations")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("../graphs/drug_distribution.png", dpi=300)
plt.close()

# Graph 2: Evidence category distribution
plt.figure(figsize=(8, 5))
df["Evidence_Category"].value_counts().plot(kind="bar")
plt.title("Distribution of Pharmacogenomic Evidence Categories")
plt.xlabel("Evidence Category")
plt.ylabel("Number of Annotations")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("../graphs/evidence_categories.png", dpi=300)
plt.close()

# Graph 3: CYP2C19 allele distribution
plt.figure(figsize=(8, 5))
df["Allele"].value_counts().sort_index().plot(kind="bar")
plt.title("Distribution of CYP2C19 Alleles in Annotations")
plt.xlabel("CYP2C19 Allele")
plt.ylabel("Number of Annotations")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("../graphs/allele_distribution.png", dpi=300)
plt.close()

print("All graphs generated successfully!")
print("Saved inside the graphs folder:")
print("1. drug_distribution.png")
print("2. evidence_categories.png")
print("3. allele_distribution.png")