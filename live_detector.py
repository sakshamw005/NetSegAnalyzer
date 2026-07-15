import csv
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import xgboost as xgb

from scapy.all import sniff
from scapy.layers.inet import IP

from flow_engine import FlowEngine
from feature_extractor import (
    FEATURE_COLUMNS,
    extract_features,
    extract_feature_vector,
)

# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_binary.json"

THRESHOLD_PATH = PROJECT_ROOT / "models" / "xgboost_threshold.json"

LOG_DIR = PROJECT_ROOT / "logs"

LOG_FILE = LOG_DIR / "flow_features.csv"

FLOW_TIMEOUT = 10.0

# ==========================================================
# MODEL LOADING
# ==========================================================

def load_model():

    model = xgb.XGBClassifier()

    model.load_model(str(MODEL_PATH))

    return model


def load_threshold():

    with open(
        THRESHOLD_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        threshold = json.load(f)["threshold"]

    return float(threshold)


# ==========================================================
# LOGGER
# ==========================================================

def initialize_logger():

    LOG_DIR.mkdir(exist_ok=True)

    if LOG_FILE.exists():
        return

    metadata = [

        "Timestamp",

        "Source IP",
        "Source Port",

        "Destination IP",
        "Destination Port",

        "Protocol",

        "Attack Score",

        "Threshold",

        "Prediction",
    ]

    header = metadata + FEATURE_COLUMNS

    with open(
        LOG_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(header)


def log_flow(
    flow,
    probability,
    prediction,
    threshold,
):

    features = extract_features(flow)

    row = [

        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        flow.src_ip,
        flow.src_port,

        flow.dst_ip,
        flow.dst_port,

        flow.protocol,

        probability,

        threshold,

        prediction,
    ]

    for column in FEATURE_COLUMNS:

        row.append(features[column])

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(row)


# ==========================================================
# FEATURE CONVERSION
# ==========================================================

def flow_to_dataframe(flow):

    vector = extract_feature_vector(flow)

    dataframe = pd.DataFrame(
        vector,
        columns=FEATURE_COLUMNS,
    )

    return dataframe


# ==========================================================
# PREDICTION
# ==========================================================

def predict_flow(
    model,
    threshold,
    flow,
):

    dataframe = flow_to_dataframe(flow)

    probability = float(
        model.predict_proba(
            dataframe
        )[0][1]
    )

    prediction = (
        "ATTACK"
        if probability >= threshold
        else "BENIGN"
    )

    return (
        probability,
        prediction,
    )