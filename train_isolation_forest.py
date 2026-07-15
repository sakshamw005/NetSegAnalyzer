import os
import time
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


DATA_DIR = r"E:\Project\NetSegAnalyzer\data\binary"

MODEL_DIR = r"E:\Project\NetSegAnalyzer\models"

X_TRAIN_PATH = os.path.join(DATA_DIR, "X_train.parquet")
Y_TRAIN_PATH = os.path.join(DATA_DIR, "y_train.parquet")

X_TEST_PATH = os.path.join(DATA_DIR, "X_test.parquet")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.parquet")


RANDOM_STATE = 42

BENIGN_TRAIN_SAMPLE_SIZE = 300_000

# Expected anomaly proportion in the test/deployment traffic.
# We use the training attack ratio only as an initial baseline.
CONTAMINATION = 0.1688


print("[+] Loading training dataset...")

X_train = pd.read_parquet(X_TRAIN_PATH)

y_train = (
    pd.read_parquet(Y_TRAIN_PATH)["BinaryLabel"]
)


print(f"Training samples : {len(X_train):,}")
print(f"Feature count    : {X_train.shape[1]}")


print("\n[+] Extracting benign training traffic...")

benign_mask = y_train == 0

X_train_benign = X_train.loc[benign_mask]


print(f"Available benign samples: {len(X_train_benign):,}")


sample_size = min(
    BENIGN_TRAIN_SAMPLE_SIZE,
    len(X_train_benign),
)


print(
    f"\n[+] Sampling {sample_size:,} benign flows "
    "for Isolation Forest training..."
)

X_iforest_train = X_train_benign.sample(
    n=sample_size,
    random_state=RANDOM_STATE,
)


# Release large training objects before model fitting.

del X_train
del y_train
del X_train_benign


print("\n[+] Initializing Isolation Forest...")

model = IsolationForest(
    n_estimators=200,
    max_samples="auto",
    contamination=CONTAMINATION,
    max_features=1.0,
    bootstrap=False,
    n_jobs=-1,
    random_state=RANDOM_STATE,
)


print("\n[+] Training Isolation Forest...")

start_time = time.time()

model.fit(X_iforest_train)

training_time = time.time() - start_time


print(
    f"Training completed in "
    f"{training_time:.2f} seconds."
)


print("\n[+] Loading test dataset...")

X_test = pd.read_parquet(X_TEST_PATH)

y_test = (
    pd.read_parquet(Y_TEST_PATH)["BinaryLabel"]
)


print(f"Testing samples: {len(X_test):,}")


print("\n[+] Running inference...")

start_time = time.time()


# Isolation Forest:
#
# predict() returns:
#     1  -> inlier
#    -1  -> anomaly
#
# Our labels:
#     0  -> benign
#     1  -> attack

raw_predictions = model.predict(X_test)

y_pred = (raw_predictions == -1).astype("int8")


# Higher Isolation Forest score means more normal.
# Negate it so higher score means more anomalous.

anomaly_scores = -model.score_samples(X_test)


inference_time = time.time() - start_time


print(
    f"Inference completed in "
    f"{inference_time:.2f} seconds."
)


print("\n========== ISOLATION FOREST RESULTS ==========")


cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()


precision = precision_score(
    y_test,
    y_pred,
    zero_division=0,
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0,
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0,
)

roc_auc = roc_auc_score(
    y_test,
    anomaly_scores,
)

pr_auc = average_precision_score(
    y_test,
    anomaly_scores,
)

false_positive_rate = fp / (fp + tn)


print("\nConfusion Matrix:")

print(cm)


print("\nMetrics:")

print(f"Precision           : {precision:.6f}")
print(f"Recall              : {recall:.6f}")
print(f"F1 Score            : {f1:.6f}")
print(f"ROC-AUC              : {roc_auc:.6f}")
print(f"PR-AUC               : {pr_auc:.6f}")
print(f"False Positive Rate  : {false_positive_rate:.6f}")


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "BENIGN",
            "ATTACK",
        ],
        digits=6,
        zero_division=0,
    )
)


print("\n[+] Saving Isolation Forest model...")

os.makedirs(
    MODEL_DIR,
    exist_ok=True,
)


MODEL_PATH = os.path.join(
    MODEL_DIR,
    "isolation_forest_baseline.joblib",
)


joblib.dump(
    model,
    MODEL_PATH,
)


print(f"Model saved to: {MODEL_PATH}")


print("\n[+] Isolation Forest baseline completed.")