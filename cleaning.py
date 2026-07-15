import pandas as pd
import numpy as np
import glob
import os

# ── 1. Load & merge all CSVs ──────────────────────────────────────────
path = r"E:\Project\NetSegAnalyzer\MachineLearningCSV\MachineLearningCVE\*.csv"
files = glob.glob(path)

dfs = []
for f in files:
    df = pd.read_csv(f, low_memory=False)
    df.columns = df.columns.str.strip()       # fix whitespace in col names
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)
print(f"Loaded: {data.shape}")

# ── 2. Drop duplicates & irrelevant columns ───────────────────────────
data.drop(columns=['Fwd Header Length.1'], inplace=True)  # known duplicate
data.drop_duplicates(inplace=True)
print(f"After dedup: {data.shape}")

# ── 3. Fix Flow Bytes/s (inf & null from duration=0 flows) ────────────
data.replace([np.inf, -np.inf], np.nan, inplace=True)
data['Flow Bytes/s'] = data['Flow Bytes/s'].fillna(0)
data['Flow Packets/s'] = data['Flow Packets/s'].fillna(0)

# ── 4. Drop remaining nulls ───────────────────────────────────────────
data.dropna(inplace=True)
print(f"After null drop: {data.shape}")

# ── 5. Fix label encoding (encoding artifact in Web Attack labels) ─────
data['Label'] = data['Label'].str.replace('â\x80\x93', '-', regex=False)
data['Label'] = data['Label'].str.strip()
print("\nLabel distribution:")
print(data['Label'].value_counts())

# ── 6. Save cleaned data ──────────────────────────────────────────────
out_path = r"E:\Project\NetSegAnalyzer\data\cleaned_cicids2017.parquet"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
data.to_parquet(out_path, index=False)
print(f"\nSaved to: {out_path}")