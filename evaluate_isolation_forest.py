import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DATA_DIR = r"E:\Project\NetSegAnalyzer\data\binary"
MODEL_DIR = r"E:\Project\NetSegAnalyzer\models"

X_TEST_PATH = os.path.join(DATA_DIR, "X_test.parquet")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.parquet")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "isolation_forest_tuned.joblib",
)

THRESHOLD_PATH = os.path.join(
    MODEL_DIR,
    "isolation_forest_threshold.json",
)


print("[+] Loading tuned Isolation Forest model...")

model = joblib.load(MODEL_PATH)


print("[+] Loading frozen threshold...")

with open(
    THRESHOLD_PATH,
    "r",
    encoding="utf-8",
) as file:
    threshold_metadata = json.load(file)


threshold = threshold_metadata["threshold"]

print(f"Frozen threshold: {threshold:.10f}")


print("\n[+] Loading untouched test dataset...")

X_test = pd.read_parquet(X_TEST_PATH)

y_test = pd.read_parquet(
    Y_TEST_PATH
)["BinaryLabel"]


print(f"Test samples  : {len(X_test):,}")
print(f"Feature count : {X_test.shape[1]}")


print("\n[+] Generating anomaly scores...")

start_time = time.time()

test_scores = -model.score_samples(X_test)

inference_time = time.time() - start_time


print(
    f"Inference completed in "
    f"{inference_time:.2f} seconds."
)


print("\n[+] Applying frozen threshold...")

test_predictions = (
    test_scores >= threshold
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
    test_scores,
)

pr_auc = average_precision_score(
    y_test,
    test_scores,
)

false_positive_rate = fp / (fp + tn)


print(
    "\n========== FINAL ISOLATION FOREST TEST RESULTS =========="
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


print("\nDetection Summary:")

print(f"True Negatives      : {tn:,}")
print(f"False Positives     : {fp:,}")
print(f"False Negatives     : {fn:,}")
print(f"True Positives      : {tp:,}")


print(
    "\n[+] Final Isolation Forest evaluation completed."
)