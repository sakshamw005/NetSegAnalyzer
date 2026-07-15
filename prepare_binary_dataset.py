import os

import pandas as pd
from sklearn.model_selection import train_test_split


DATA_PATH = (
    r"E:\Project\NetSegAnalyzer\data"
    r"\cleaned_cicids2017.parquet"
)

OUTPUT_DIR = r"E:\Project\NetSegAnalyzer\data\binary"

TEST_SIZE = 0.20
RANDOM_STATE = 42


CONSTANT_FEATURES = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]


print("[+] Loading cleaned CICIDS2017 dataset...")

data = pd.read_parquet(DATA_PATH)


print("\n[+] Fixing label encoding artifacts...")

data["Label"] = (
    data["Label"]
    .str.replace("\ufffd", "-", regex=False)
    .str.strip()
)


print("\n[+] Dropping constant features...")

existing_constant_features = [
    column
    for column in CONSTANT_FEATURES
    if column in data.columns
]

data.drop(
    columns=existing_constant_features,
    inplace=True
)

print(
    f"Dropped {len(existing_constant_features)} "
    "constant features."
)


print("\n[+] Creating binary labels...")

data["BinaryLabel"] = (
    data["Label"] != "BENIGN"
).astype("int8")


print("\nBinary class distribution:")

print(
    data["BinaryLabel"]
    .value_counts()
    .sort_index()
)

print("\nBinary class percentages:")

print(
    data["BinaryLabel"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
)


print("\n[+] Separating features and target...")

X = data.drop(
    columns=[
        "Label",
        "BinaryLabel",
    ]
)

y = data["BinaryLabel"]


print(f"Feature count: {X.shape[1]}")

print(f"Samples: {X.shape[0]:,}")


print("\n[+] Performing stratified train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)


print("\n========== SPLIT SUMMARY ==========")

print(f"Training samples : {len(X_train):,}")
print(f"Testing samples  : {len(X_test):,}")

print("\nTraining distribution:")

print(
    y_train
    .value_counts()
    .sort_index()
)

print("\nTesting distribution:")

print(
    y_test
    .value_counts()
    .sort_index()
)


print("\n[+] Saving datasets...")

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


X_train.to_parquet(
    os.path.join(
        OUTPUT_DIR,
        "X_train.parquet"
    ),
    index=False
)

X_test.to_parquet(
    os.path.join(
        OUTPUT_DIR,
        "X_test.parquet"
    ),
    index=False
)

y_train.to_frame(
    name="BinaryLabel"
).to_parquet(
    os.path.join(
        OUTPUT_DIR,
        "y_train.parquet"
    ),
    index=False
)

y_test.to_frame(
    name="BinaryLabel"
).to_parquet(
    os.path.join(
        OUTPUT_DIR,
        "y_test.parquet"
    ),
    index=False
)


print("\n[+] Binary dataset preparation completed.")