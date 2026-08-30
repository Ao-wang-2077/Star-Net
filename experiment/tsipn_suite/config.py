"""TSIPN Phase-1 experiment configuration."""
import os
from pathlib import Path

# Bundle-root: this file lives at experiment/tsipn_suite/config.py
_BUNDLE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("GCNLSTM_ROOT", str(_BUNDLE)))
SUITE = ROOT / "experiment" / "tsipn_suite"
RESULTS = Path(os.environ.get("RESULTS_DIR", str(SUITE / "results")))
LOGS = Path(os.environ.get("LOGS_DIR", str(SUITE / "logs")))
SPLITS = SUITE / "splits"
SYNTHETIC = SUITE / "synthetic"

PYTHON = os.environ.get("PYTHON", "python")

DATASETS = {
    "510": ROOT / "20240510" / "data_all.pkl",
    "stk5s_20240510_d1": ROOT / "data" / "stk_hpop_5s_prepared_d1" / "event_20240510_0512_data_all.pkl",
    "stk5s_20240511_d1": ROOT / "data" / "stk_hpop_5s_prepared_d1" / "event_20240511_data_all.pkl",
    "stk5s_20240512_d1": ROOT / "data" / "stk_hpop_5s_prepared_d1" / "event_20240512_data_all.pkl",
    "stk5s_20230420_d1": ROOT / "data" / "stk_hpop_5s_prepared_d1" / "event_20230420_0428_data_all.pkl",
    "stk5s_20231102_d1": ROOT / "data" / "stk_hpop_5s_prepared_d1" / "event_20231102_1109_data_all.pkl",
    "stk5s_20241007_d1": ROOT / "data" / "stk_hpop_5s_prepared_d1" / "event_20241007_1015_data_all.pkl",
    "stk5s_20250529_d1": ROOT / "data" / "stk_hpop_5s_prepared_d1" / "event_20250529_0605_data_all.pkl",
    # Multi-day 04:00–08:00 concat (pairwise screening uses May 2024 concat + STK labels)
    "stk5s_20240510": ROOT / "data" / "stk_hpop_5s_prepared" / "event_20240510_0512_data_all.pkl",
}

# Seconds between ephemeris samples (residual Euler step)
DATASET_DT_S = {
    "510": 5.0,
    "stk5s_20240510_d1": 5.0,
    "stk5s_20240511_d1": 5.0,
    "stk5s_20240512_d1": 5.0,
    "stk5s_20230420_d1": 5.0,
    "stk5s_20231102_d1": 5.0,
    "stk5s_20241007_d1": 5.0,
    "stk5s_20250529_d1": 5.0,
    "stk5s_20240510": 5.0,
}

EXISTING_UNC = {}

PAIRWISE_LABELS = ROOT / "data" / "pairwise_labels"
STK_LABELS = ROOT / "STK_reference_dataset" / "labels"
STK_SCAN = ROOT / "STK_reference_dataset" / "config" / "close_pairs_scan.csv"

SEQ_LEN = 24
PRED_LEN = 12
SAMPLE_INTERVAL_S = 5.0
THRESHOLD = 0.4

# Strict non-overlapping time-block split (Scheme A)
TRAIN_RATIO = 0.60
VALID_RATIO = 0.20
TEST_RATIO = 0.20

SEEDS = [0, 1, 2, 3, 4]
NODE_COUNTS = [40, 80, 120, 162]

# Reduced epochs for multi-seed / scale sweep; override via CLI for full runs
DEFAULT_EPOCHS_SWEEP = 800
DEFAULT_EPOCHS_FULL = 2500
BATCH_SIZE = 16  # H100 80GB: 16 is safe with pred-step checkpoint; 24–32 often fits
LR = 1e-4
HIDDEN = 256
GAT_HID = 64
GAT_OUT = 16
NHEADS = 6
LSTM_LAYERS = 3

CHI2_3_QUANTILES = {
    0.50: 2.365973,
    0.68: 3.526741,
    0.90: 6.251389,
    0.95: 7.814728,
    0.99: 11.344867,
}
