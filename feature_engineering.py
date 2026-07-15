import pandas as pd

DATA_PATH = r"E:\Project\NetSegAnalyzer\data\cleaned_cicids2017.parquet"

print("[+] Loading cleaned CICIDS2017 dataset...")

data = pd.read_parquet(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

print(f"Rows     : {data.shape[0]:,}")
print(f"Columns  : {data.shape[1]}")

memory_mb = data.memory_usage(deep=True).sum() / (1024 ** 2)
print(f"Memory   : {memory_mb:.2f} MB")


print("\n========== DATA TYPES ==========")

dtype_counts = data.dtypes.value_counts()

for dtype, count in dtype_counts.items():
    print(f"{dtype}: {count} columns")


print("\n========== NON-NUMERIC FEATURES ==========")

non_numeric_columns = data.select_dtypes(exclude="number").columns.tolist()

print(non_numeric_columns)


print("\n========== CONSTANT FEATURES ==========")

feature_columns = data.drop(columns=["Label"])

unique_counts = feature_columns.nunique()

constant_features = unique_counts[unique_counts <= 1].index.tolist()

print(f"Constant feature count: {len(constant_features)}")

for feature in constant_features:
    print(feature)


print("\n========== CLASS DISTRIBUTION ==========")

class_counts = data["Label"].value_counts()

class_percentages = (
    data["Label"]
    .value_counts(normalize=True)
    .mul(100)
)

class_distribution = pd.DataFrame({
    "Count": class_counts,
    "Percentage": class_percentages
})

print(class_distribution)


print("\n========== RARE CLASSES ==========")

RARE_CLASS_THRESHOLD = 1000

rare_classes = class_counts[class_counts < RARE_CLASS_THRESHOLD]

print(rare_classes)


print("\n[+] Dataset profiling completed.")