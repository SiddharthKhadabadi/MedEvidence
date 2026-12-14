
import pandas as pd
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "data" / "article_manifest.csv"

df = pd.read_csv(MANIFEST_PATH)

print("\n========== DATASET OVERVIEW ==========")

print("Total documents:", len(df))
print("Unique document IDs:", df["document_id"].nunique())
print("Unique file hashes:", df["sha256"].nunique())

print("\n========== DOCUMENTS PER DRUG ==========")

print(df["drug"].value_counts())

print("\n========== DOCUMENT TYPES ==========")

print(df["article_type"].value_counts())

print("\n========== PUBLICATION YEARS ==========")

print(df["year"].value_counts().sort_index())

print("\n========== LICENCES ==========")

print(df["license"].value_counts())

print("\n========== WORD COUNT STATISTICS ==========")

print(df["word_count"].describe())

print("Total words:", df["word_count"].sum())

print("\n========== MISSING METADATA ==========")

print(df.isna().sum())

print("\n========== FILE INTEGRITY ==========")

missing_files = []
invalid_hashes = []

for _, row in df.iterrows():

    path = ROOT / row["file_path"]

    if not path.exists():
        missing_files.append(row["document_id"])
        continue

    actual_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if actual_hash != row["sha256"]:
        invalid_hashes.append(row["document_id"])

print("Missing files:", missing_files)
print("Hash mismatches:", invalid_hashes)

print("\n========== ARTICLE TITLES ==========")

for _, row in df.iterrows():

    print(f"\n[{row['document_id']}]")
    print("Drug:", row["drug"])
    print("Title:", row["title"])
    print("Year:", row["year"])
    print("Words:", row["word_count"])
