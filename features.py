import pandas as pd
import glob

path = r"E:\Project\NetSegAnalyzer\MachineLearningCSV\MachineLearningCVE\*.csv"
files = glob.glob(path)

dfs = []
for f in files:
    df = pd.read_csv(f, low_memory=False)
    df.columns = df.columns.str.strip()  # remove leading/trailing whitespace
    dfs.append(df)

combined = pd.concat(dfs, ignore_index=True)

print("Combined shape:", combined.shape)
print("\nAll labels:")
print(combined['Label'].value_counts())
print("\nNull counts (top 10):")
print(combined.isnull().sum().sort_values(ascending=False).head(10))
print("\nInf check:")
import numpy as np
print((combined.replace([np.inf, -np.inf], np.nan).isnull().sum() - combined.isnull().sum()).sort_values(ascending=False).head(10))