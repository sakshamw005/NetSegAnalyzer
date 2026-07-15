import json
import os
import time

import joblib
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
from sklearn.model_selection import train_test_split


DATA_DIR = r"E:\Project\NetSegAnalyzer\data\binary"
MODEL_DIR = r"E:\Project\NetSegAnalyzer\models"

X_TRAIN_PATH = os.path.join(DATA_DIR, "X_train.parquet")
Y_TRAIN_PATH = os.path.join(DATA_DIR, "y_train.parquet")

X_TEST_PATH = os.path.join(DATA_DIR, "X_test.parquet")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.parquet")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "xgboost_binary.json",
)

THRESHOLD_PATH = os.path.join(
    MODEL_DIR,
    "xgboost_threshold.json",
)

METRICS_PATH = os.path.join(
    MODEL_DIR,
    "xgboost_metrics.json",
)


RANDOM_STATE = 42

VALIDATION_SIZE = 0.20


print("[+] Loading binary training dataset...")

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


# Release original references.

del X
del y


print(f"Model-training samples : {len(X_model_train):,}")
print(f"Validation samples     : {len(X_validation):,}")


print("\nTraining distribution:")

print(
    y_model_train
    .value_counts()
    .sort_index()
)


print("\nValidation distribution:")

print(
    y_validation
    .value_counts()
    .sort_index()
)


negative_count = int(
    (y_model_train == 0).sum()
)

positive_count = int(
    (y_model_train == 1).sum()
)


scale_pos_weight = (
    negative_count / positive_count
)


print(
    f"\n[+] scale_pos_weight: "
    f"{scale_pos_weight:.6f}"
)


print("\n[+] Initializing XGBoost classifier...")


model = xgb.XGBClassifier(

    # Binary classification.

    objective="binary:logistic",

    eval_metric="aucpr",


    # Controlled baseline complexity.

    n_estimators=500,

    learning_rate=0.05,

    max_depth=6,

    min_child_weight=1,

    gamma=0,


    # Regularization.

    subsample=0.8,

    colsample_bytree=0.8,

    reg_alpha=0.0,

    reg_lambda=1.0,


    # Handle class imbalance.

    scale_pos_weight=scale_pos_weight,


    # Resource-efficient tree construction.

    tree_method="hist",

    max_bin=256,


    # CPU parallelism.

    n_jobs=-1,

    random_state=RANDOM_STATE,
)


print("\n[+] Training XGBoost...")


start_time = time.time()


model.fit(

    X_model_train,

    y_model_train,

    eval_set=[
        (
            X_validation,
            y_validation,
        )
    ],

    verbose=25,
)


training_time = time.time() - start_time


print(
    f"\nTraining completed in "
    f"{training_time:.2f} seconds."
)


# Training data no longer needed.

del X_model_train
del y_model_train


print("\n[+] Generating validation probabilities...")


validation_probabilities = model.predict_proba(
    X_validation
)[:, 1]


validation_roc_auc = roc_auc_score(
    y_validation,
    validation_probabilities,
)

validation_pr_auc = average_precision_score(
    y_validation,
    validation_probabilities,
)


print("\nValidation ranking metrics:")

print(
    f"ROC-AUC : "
    f"{validation_roc_auc:.6f}"
)

print(
    f"PR-AUC  : "
    f"{validation_pr_auc:.6f}"
)


print("\n[+] Searching validation thresholds...")


# Search practical classification thresholds.

thresholds = np.linspace(
    0.05,
    0.95,
    181,
)


best_result = None


for threshold in thresholds:

    predictions = (
        validation_probabilities >= threshold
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


    false_positive_rate = fp / (
        fp + tn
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


print(
    "\n========== BEST VALIDATION THRESHOLD =========="
)


print(
    f"Threshold           : "
    f"{best_result['threshold']:.6f}"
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


# Validation data no longer required.

del X_validation
del y_validation
del validation_probabilities


print("\n[+] Saving trained XGBoost model...")


os.makedirs(
    MODEL_DIR,
    exist_ok=True,
)


model.save_model(MODEL_PATH)


threshold_metadata = {

    "threshold":
        best_result["threshold"],

    "selection_metric":
        "attack_f1",

    "validation_precision":
        best_result["precision"],

    "validation_recall":
        best_result["recall"],

    "validation_f1":
        best_result["f1"],

    "validation_false_positive_rate":
        best_result["false_positive_rate"],

    "validation_roc_auc":
        float(validation_roc_auc),

    "validation_pr_auc":
        float(validation_pr_auc),

    "scale_pos_weight":
        float(scale_pos_weight),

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


print(f"Model saved     : {MODEL_PATH}")
print(f"Threshold saved : {THRESHOLD_PATH}")


print(
    "\n[+] Loading untouched test dataset..."
)


X_test = pd.read_parquet(X_TEST_PATH)

y_test = pd.read_parquet(
    Y_TEST_PATH
)["BinaryLabel"]


print(f"Test samples: {len(X_test):,}")


print("\n[+] Running final XGBoost inference...")


start_time = time.time()


test_probabilities = model.predict_proba(
    X_test
)[:, 1]


inference_time = time.time() - start_time


test_predictions = (
    test_probabilities
    >= best_result["threshold"]
).astype("int8")


tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1],
).ravel()


test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0,
)

test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0,
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0,
)

test_roc_auc = roc_auc_score(
    y_test,
    test_probabilities,
)

test_pr_auc = average_precision_score(
    y_test,
    test_probabilities,
)

test_fpr = fp / (fp + tn)


print(
    "\n========== FINAL XGBOOST TEST RESULTS =========="
)


print("\nConfusion Matrix:")

print(
    np.array([
        [tn, fp],
        [fn, tp],
    ])
)


print("\nMetrics:")

print(f"Precision           : {test_precision:.6f}")
print(f"Recall              : {test_recall:.6f}")
print(f"F1 Score            : {test_f1:.6f}")
print(f"ROC-AUC              : {test_roc_auc:.6f}")
print(f"PR-AUC               : {test_pr_auc:.6f}")
print(f"False Positive Rate  : {test_fpr:.6f}")
print(f"Inference Time       : {inference_time:.2f} seconds")


print("\nDetection Summary:")

print(f"True Negatives      : {tn:,}")
print(f"False Positives     : {fp:,}")
print(f"False Negatives     : {fn:,}")
print(f"True Positives      : {tp:,}")


metrics = {

    "precision":
        float(test_precision),

    "recall":
        float(test_recall),

    "f1":
        float(test_f1),

    "roc_auc":
        float(test_roc_auc),

    "pr_auc":
        float(test_pr_auc),

    "false_positive_rate":
        float(test_fpr),

    "true_negatives":
        int(tn),

    "false_positives":
        int(fp),

    "false_negatives":
        int(fn),

    "true_positives":
        int(tp),

    "inference_time_seconds":
        float(inference_time),

    "training_time_seconds":
        float(training_time),
}


with open(
    METRICS_PATH,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        metrics,
        file,
        indent=4,
    )


print(f"\nMetrics saved: {METRICS_PATH}")


print("\n[+] XGBoost binary training completed.")