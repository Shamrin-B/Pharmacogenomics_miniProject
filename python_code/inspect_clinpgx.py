import pandas as pd

file_path = "../dataset/annotations.parquet"

df = pd.read_parquet(file_path)

print("\n========== DATASET OVERVIEW ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

text_columns = df.select_dtypes(include="object").columns

mask = df[text_columns].astype(str).apply(
    lambda col: col.str.contains(
        "CYP2C19|citalopram|escitalopram",
        case=False,
        na=False
    )
).any(axis=1)

filtered = df[mask]

print("\n========== MATCHING RECORDS ==========")
print("Matching records:", len(filtered))
print(filtered.head(20).to_string())

filtered.to_csv(
    "../dataset/clinpgx_relevant_annotations.csv",
    index=False
)

print("\nFiltered records saved successfully!")