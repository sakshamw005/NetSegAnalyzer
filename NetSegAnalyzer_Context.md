# NetSeg Analyzer — Project Context & Progress Log

## Project Overview
NetSeg Analyzer is a network anomaly detection and segmentation analysis tool.
- **Stack:** Python, Scapy, Isolation Forest, XGBoost, CICIDS2017 dataset
- **Goal:** Detect anomalous network traffic flows + identify segmentation violations (traffic crossing subnet/VLAN boundaries it shouldn't)
- **Architecture Decision:** ML/DL core first → live capture pipeline → integration layer (REST API + dashboard)

---

## Development Roadmap (Agreed)

### Phase 1 — Data Layer ✅ IN PROGRESS
- Live Capture Pipeline (Scapy/PyShark → flow features)
- Dataset Ingestion Pipeline (CICIDS2017 → unified schema)
- Merge & Store (Parquet)

### Phase 2 — Feature Engineering
- Flow aggregation (5-tuple)
- Statistical features (mean/std of packet sizes, IAT)
- Segment context features (src/dst subnet, VLAN)
- Encoding, scaling, SMOTE for class imbalance

### Phase 3 — Model Training
- Baseline: Isolation Forest (unsupervised)
- Supervised: XGBoost / Random Forest
- DL (later): LSTM or 1D-CNN for sequential patterns
- Experiment tracking (MLflow or JSON logs)

### Phase 4 — Evaluation
- Train/test split + cross-validation
- Metrics: F1, Precision, Recall, AUC-ROC, Confusion Matrix
- Test on held-out CICIDS + live captured data separately

### Phase 5 — Integration (last)
- REST API wrapper around trained model
- Live capture engine → real-time inference
- Dashboard / alerting layer

---

## Dataset Decision

**Using: CICIDS2017 only** (no combining with other datasets — unnecessary complexity)

### Why CICIDS2017 is sufficient:
- 2.8M samples
- 78 flow-level features (CICFlowMeter)
- 14 attack categories
- Already downloaded and cleaned

### Other datasets evaluated but rejected for now:
- UNSW-NB15 — good but redundant
- CSE-CIC-IDS2018 — upgrade to 2017 but not needed
- LANL — real lateral movement but complex
- CTU-13, NF-UQ-NIDS, Bot-IoT — niche/overkill

### Key limitation of CICIDS2017:
- Captured on flat lab network — no segment/VLAN context
- Teaches "attack pattern detection" but NOT "wrong segment crossing"
- Segmentation policy logic comes from live capture pipeline (built later)

---

## Dataset Details

**Files:** 8 day-wise CSVs in `E:\Project\NetSegAnalyzer\MachineLearningCSV\MachineLearningCVE\`
- Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
- Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
- Friday-WorkingHours-Morning.pcap_ISCX.csv
- Monday-WorkingHours.pcap_ISCX.csv (benign only)
- Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
- Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
- Tuesday-WorkingHours.pcap_ISCX.csv
- Wednesday-WorkingHours.pcap_ISCX.csv

**Raw combined shape:** (2,830,743 × 79)

**Features:** 78 features + 1 Label column
- Leading whitespace in column names → fixed with `.str.strip()`
- `Fwd Header Length.1` → duplicate column, dropped
- `Flow Bytes/s` → 1358 nulls (division by zero in duration=0 flows) → filled with 0
- No src/dst IP or Protocol column in ML CSVs (CICFlowMeter drops them)

**Label Distribution (after cleaning):**
```
BENIGN                  2,096,484
DoS Hulk                  172,849
DDoS                      128,016
PortScan                   90,819
DoS GoldenEye              10,286
FTP-Patator                 5,933
DoS slowloris               5,385
DoS Slowhttptest            5,228
SSH-Patator                 3,219
Bot                         1,953
Web Attack - Brute Force    1,470
Web Attack - XSS              652
Infiltration                   36
Web Attack - Sql Injection     21
Heartbleed                     11
```

**Issues to handle:**
- Severe class imbalance — Heartbleed (11), SQL Injection (21) nearly unusable standalone
- Web Attack label encoding artifact (`â\x80\x93`) — fix with str.replace
- Strategy: group rare classes or drop them during training

---

## Completed Steps

### Step 1 — Feature Inspection ✅
Script `features.py` — loaded Monday CSV, printed columns, shape, label distribution

### Step 2 — Data Cleaning ✅
Script `cleaning.py`:
```python
import pandas as pd
import numpy as np
import glob
import os

path = r"E:\Project\NetSegAnalyzer\MachineLearningCSV\MachineLearningCVE\*.csv"
files = glob.glob(path)

dfs = []
for f in files:
    df = pd.read_csv(f, low_memory=False)
    df.columns = df.columns.str.strip()
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)

data.drop(columns=['Fwd Header Length.1'], inplace=True)
data.drop_duplicates(inplace=True)

data.replace([np.inf, -np.inf], np.nan, inplace=True)
data['Flow Bytes/s'] = data['Flow Bytes/s'].fillna(0)
data['Flow Packets/s'] = data['Flow Packets/s'].fillna(0)
data.dropna(inplace=True)

data['Label'] = data['Label'].str.replace('â\x80\x93', '-', regex=False)
data['Label'] = data['Label'].str.strip()

out_path = r"E:\Project\NetSegAnalyzer\data\cleaned_cicids2017.parquet"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
data.to_parquet(out_path, index=False)
```

**Output:** `E:\Project\NetSegAnalyzer\data\cleaned_cicids2017.parquet`
- Shape after cleaning: (2,522,362 × 78)
- Requires `pyarrow`: `pip install pyarrow`

---

## Next Step (WHERE WE STOPPED)

**Phase 2 — Feature Engineering**
Load the cleaned parquet and:
1. Handle class imbalance (group rare classes or apply SMOTE)
2. Encode labels (LabelEncoder)
3. Scale features (StandardScaler or RobustScaler)
4. Train/test split
5. Move to model training (Isolation Forest → XGBoost)

Starting script:
```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split

data = pd.read_parquet(r"E:\Project\NetSegAnalyzer\data\cleaned_cicids2017.parquet")

X = data.drop(columns=['Label'])
y = data['Label']

le = LabelEncoder()
y_encoded = le.fit_transform(y)

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
```

---

## Project File Structure
```
E:\Project\NetSegAnalyzer\
├── MachineLearningCSV\
│   └── MachineLearningCVE\       ← 8 raw CSVs
├── data\
│   └── cleaned_cicids2017.parquet ← cleaned dataset
├── features.py                    ← inspection script
└── cleaning.py                    ← cleaning script
```
