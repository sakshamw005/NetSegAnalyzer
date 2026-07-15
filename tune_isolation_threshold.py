import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


DATA_DIR = r"E:\Project\NetSegAnalyzer\data\binary"

MODEL_DIR = r"E:\Project\NetSegAnalyzer\models"

X_TRAIN_PATH = os.path.join(DATA_DIR, "X_train.parquet")
Y_TRAIN_PATH = os.path.join(DATA_DIR, "y_train.parquet")


RANDOM_STATE = 42

VALIDATION_SIZE = 0.20

BENIGN_TRAIN_SAMPLE_SIZE = 300_000

N_ESTIMATORS = 200


print("[+] Loading training dataset...")

X = pd.read_parquet(X_TRAIN_PATH)

y = pd.read_parquet(
    Y_TRAIN_PATH
)["BinaryLabel"]


print(f"Samples       : {len(X):,}")
print(f"Feature count : {X.shape[1]}")


print("\n[+] Creating model-training and validation sets...")

X_model_train, X_validation, y_model_train, y_validation = (
    train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
)


print(f"Model-training samples : {len(X_model_train):,}")
print(f"Validation samples     : {len(X_validation):,}")


print("\nValidation distribution:")

print(
    y_validation
    .value_counts()
    .sort_index()
)


print("\n[+] Extracting benign model-training traffic...")

X_benign = X_model_train.loc[
    y_model_train == 0
]


print(f"Available benign samples: {len(X_benign):,}")


sample_size = min(
    BENIGN_TRAIN_SAMPLE_SIZE,
    len(X_benign),
)


X_iforest_train = X_benign.sample(
    n=sample_size,
    random_state=RANDOM_STATE,
)


print(
    f"Isolation Forest training samples: "
    f"{len(X_iforest_train):,}"
)


# Release objects no longer required.

del X
del y
del X_model_train
del y_model_train
del X_benign


print("\n[+] Training Isolation Forest...")

model = IsolationForest(
    n_estimators=N_ESTIMATORS,

    # We will select our own threshold.
    # Therefore predict()'s built-in threshold is irrelevant.
    contamination="auto",

    max_samples="auto",
    max_features=1.0,
    bootstrap=False,
    n_jobs=-1,
    random_state=RANDOM_STATE,
)


start_time = time.time()

model.fit(X_iforest_train)

training_time = time.time() - start_time


print(
    f"Training completed in "
    f"{training_time:.2f} seconds."
)


del X_iforest_train


print("\n[+] Generating validation anomaly scores...")


start_time = time.time()


# Higher value = more anomalous.

validation_scores = -model.score_samples(
    X_validation
)


scoring_time = time.time() - start_time


print(
    f"Validation scoring completed in "
    f"{scoring_time:.2f} seconds."
)


print("\nValidation ranking metrics:")

roc_auc = roc_auc_score(
    y_validation,
    validation_scores,
)

pr_auc = average_precision_score(
    y_validation,
    validation_scores,
)


print(f"ROC-AUC : {roc_auc:.6f}")
print(f"PR-AUC  : {pr_auc:.6f}")


print("\n[+] Searching candidate thresholds...")


# Percentile-based thresholds are preferable to arbitrary
# min/max spacing because anomaly scores are not uniformly
# distributed.

percentiles = np.linspace(
    50,
    99.9,
    300,
)

thresholds = np.unique(
    np.percentile(
        validation_scores,
        percentiles,
    )
)


best_result = None


for threshold in thresholds:

    predictions = (
        validation_scores >= threshold
    ).astype("int8")


    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1],
    ).ravel()


    precision = precision_score(
        y_validation,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_validation,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_validation,
        predictions,
        zero_division=0,
    )


    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )


    result = {
        "threshold": float(threshold),

        "precision": float(precision),

        "recall": float(recall),

        "f1": float(f1),

        "false_positive_rate": float(
            false_positive_rate
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


    if (
        best_result is None
        or result["f1"] > best_result["f1"]
    ):
        best_result = result


print("\n========== BEST VALIDATION THRESHOLD ==========")

print(
    f"Threshold           : "
    f"{best_result['threshold']:.10f}"
)

print(
    f"Precision           : "
    f"{best_result['precision']:.6f}"
)

print(
    f"Recall              : "
    f"{best_result['recall']:.6f}"
)

print(
    f"F1 Score            : "
    f"{best_result['f1']:.6f}"
)

print(
    f"False Positive Rate : "
    f"{best_result['false_positive_rate']:.6f}"
)


print("\nConfusion Matrix:")

print(
    np.array([
        [
            best_result["tn"],
            best_result["fp"],
        ],
        [
            best_result["fn"],
            best_result["tp"],
        ],
    ])
)


print("\n[+] Saving tuned model and threshold...")


os.makedirs(
    MODEL_DIR,
    exist_ok=True,
)


MODEL_PATH = os.path.join(
    MODEL_DIR,
    "isolation_forest_tuned.joblib",
)


THRESHOLD_PATH = os.path.join(
    MODEL_DIR,
    "isolation_forest_threshold.json",
)


joblib.dump(
    model,
    MODEL_PATH,
)


threshold_metadata = {
    "threshold": best_result["threshold"],

    "selection_metric": "attack_f1",

    "validation_precision":
        best_result["precision"],

    "validation_recall":
        best_result["recall"],

    "validation_f1":
        best_result["f1"],

    "validation_false_positive_rate":
        best_result["false_positive_rate"],

    "validation_roc_auc":
        float(roc_auc),

    "validation_pr_auc":
        float(pr_auc),

    "training_sample_size":
        int(sample_size),

    "random_state":
        RANDOM_STATE,
}


with open(
    THRESHOLD_PATH,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        threshold_metadata,
        file,
        indent=4,
    )


print(f"Model saved to     : {MODEL_PATH}")

print(f"Threshold saved to : {THRESHOLD_PATH}")


print("\n[+] Threshold tuning completed.")