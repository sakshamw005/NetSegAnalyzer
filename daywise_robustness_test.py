import glob
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DATA_DIR = (
    r"E:\Project\NetSegAnalyzer"
    r"\MachineLearningCSV\MachineLearningCVE"
)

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


def load_and_clean_csv(path):

    filename = os.path.basename(path)

    print(f"[+] Loading: {filename}")

    df = pd.read_csv(
        path,
        low_memory=False,
    )

    df.columns = df.columns.str.strip()

    # Remove duplicated CICFlowMeter column.

    if "Fwd Header Length.1" in df.columns:
        df.drop(
            columns=["Fwd Header Length.1"],
            inplace=True,
        )

    # Match canonical cleaning pipeline.

    df.drop_duplicates(inplace=True)

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    if "Flow Bytes/s" in df.columns:
        df["Flow Bytes/s"] = (
            df["Flow Bytes/s"].fillna(0)
        )

    if "Flow Packets/s" in df.columns:
        df["Flow Packets/s"] = (
            df["Flow Packets/s"].fillna(0)
        )

    df.dropna(inplace=True)

    # Fix label encoding artifacts.

    df["Label"] = (
        df["Label"]
        .str.replace("\ufffd", "-", regex=False)
        .str.replace("â\x80\x93", "-", regex=False)
        .str.strip()
    )

    # Binary target.

    df["BinaryLabel"] = (
        df["Label"] != "BENIGN"
    ).astype("int8")

    # Remove non-model columns.

    df.drop(
        columns=["Label"],
        inplace=True,
    )

    existing_constant_features = [
        column
        for column in CONSTANT_FEATURES
        if column in df.columns
    ]

    df.drop(
        columns=existing_constant_features,
        inplace=True,
    )

    print(
        f"    Samples: {len(df):,} | "
        f"Attacks: {df['BinaryLabel'].sum():,}"
    )

    return df


print(
    "========== DAY-WISE ROBUSTNESS TEST =========="
)


all_files = glob.glob(
    os.path.join(DATA_DIR, "*.csv")
)


train_files = []

test_files = []


for path in all_files:

    filename = os.path.basename(path)

    if filename.startswith("Friday"):
        test_files.append(path)

    else:
        train_files.append(path)


print("\nTraining files:")

for path in train_files:
    print(f"  {os.path.basename(path)}")


print("\nTesting files:")

for path in test_files:
    print(f"  {os.path.basename(path)}")


if not train_files:
    raise RuntimeError(
        "No training CSV files found."
    )


if not test_files:
    raise RuntimeError(
        "No Friday testing CSV files found."
    )


print("\n[+] Loading and cleaning training files...")


train_frames = [
    load_and_clean_csv(path)
    for path in train_files
]


print("\n[+] Combining training dataset...")


train_data = pd.concat(
    train_frames,
    ignore_index=True,
)


del train_frames


print("\n[+] Loading and cleaning testing files...")


test_frames = [
    load_and_clean_csv(path)
    for path in test_files
]


print("\n[+] Combining testing dataset...")


test_data = pd.concat(
    test_frames,
    ignore_index=True,
)


del test_frames


print("\n========== DATASET SUMMARY ==========")


print(f"Training samples : {len(train_data):,}")

print(f"Testing samples  : {len(test_data):,}")


print("\nTraining distribution:")

print(
    train_data["BinaryLabel"]
    .value_counts()
    .sort_index()
)


print("\nTesting distribution:")

print(
    test_data["BinaryLabel"]
    .value_counts()
    .sort_index()
)


X_train = train_data.drop(
    columns=["BinaryLabel"]
)

y_train = train_data["BinaryLabel"]


X_test = test_data.drop(
    columns=["BinaryLabel"]
)

y_test = test_data["BinaryLabel"]


del train_data
del test_data


# Guarantee identical feature ordering.

X_test = X_test[X_train.columns]


negative_count = int(
    (y_train == 0).sum()
)

positive_count = int(
    (y_train == 1).sum()
)


if positive_count == 0:
    raise RuntimeError(
        "Training dataset contains no attacks."
    )


scale_pos_weight = (
    negative_count / positive_count
)


print(
    f"\n[+] scale_pos_weight: "
    f"{scale_pos_weight:.6f}"
)


print("\n[+] Initializing XGBoost...")


model = xgb.XGBClassifier(

    objective="binary:logistic",

    eval_metric="aucpr",

    n_estimators=200,

    learning_rate=0.05,

    max_depth=6,

    min_child_weight=1,

    gamma=0,

    subsample=0.8,

    colsample_bytree=0.8,

    reg_alpha=0.0,

    reg_lambda=1.0,

    scale_pos_weight=scale_pos_weight,

    tree_method="hist",

    max_bin=256,

    n_jobs=-1,

    random_state=RANDOM_STATE,
)


print("\n[+] Training XGBoost...")


start_time = time.time()


model.fit(
    X_train,
    y_train,
    verbose=False,
)


training_time = time.time() - start_time


print(
    f"Training completed in "
    f"{training_time:.2f} seconds."
)


# Release training data before inference.

del X_train
del y_train


print("\n[+] Running inference on unseen Friday traffic...")


start_time = time.time()


test_probabilities = model.predict_proba(
    X_test
)[:, 1]


inference_time = time.time() - start_time


# Use standard probability threshold.
#
# We intentionally do not tune the threshold on Friday
# because Friday is the unseen robustness test set.

THRESHOLD = 0.50


test_predictions = (
    test_probabilities >= THRESHOLD
).astype("int8")


tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1],
).ravel()


precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0,
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0,
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0,
)

roc_auc = roc_auc_score(
    y_test,
    test_probabilities,
)

pr_auc = average_precision_score(
    y_test,
    test_probabilities,
)

false_positive_rate = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else 0.0
)


print(
    "\n========== DAY-WISE ROBUSTNESS RESULTS =========="
)


print("\nConfusion Matrix:")

print(
    np.array([
        [tn, fp],
        [fn, tp],
    ])
)


print("\nMetrics:")

print(f"Precision           : {precision:.6f}")
print(f"Recall              : {recall:.6f}")
print(f"F1 Score            : {f1:.6f}")
print(f"ROC-AUC              : {roc_auc:.6f}")
print(f"PR-AUC               : {pr_auc:.6f}")
print(f"False Positive Rate  : {false_positive_rate:.6f}")
print(f"Training Time        : {training_time:.2f} seconds")
print(f"Inference Time       : {inference_time:.2f} seconds")


print("\nDetection Summary:")

print(f"True Negatives      : {tn:,}")
print(f"False Positives     : {fp:,}")
print(f"False Negatives     : {fn:,}")
print(f"True Positives      : {tp:,}")


print(
    "\n[+] Day-wise robustness test completed."
)