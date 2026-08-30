# STAR-Net

Constellation-scale **60 s** orbit forecast (12 × 5 s) with a residual GAT–LSTM (STAR-Net), static-graph / LSTM / GraphWaveNet-lite baselines, two-stage Gaussian uncertainty, and optional conjunction screening.

This archive is meant to be pushed to GitHub as-is: **training code + HPOP ephemeris pickles**. Trained checkpoints and attention NPZ dumps are **not** included (hundreds of MB to several GB).

## Requirements

- Python 3.11
- PyTorch 2.4.x with CUDA 12.4 (H100 / sm_90). CPU can load data and run tiny tests; full training needs a GPU.
- See `requirements.txt` and `environment.yml`.

```bash
# 1) PyTorch for your CUDA (example: CUDA 12.4)
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124

# 2) the rest
pip install -r requirements.txt
```

Docker (same stack as the original ACP H100 image):

```bash
docker build -t starnet:h100-final .
```

## Repository layout

```text
STAR-Net/
├── README.md
├── requirements.txt
├── environment.yml
├── Dockerfile
├── model.py                 # GATLSTM / GCNLSTM / GATLSTMunc / GATLSTMjoint
├── loss.py                  # proper 3D Gaussian NLL (no torch.abs)
├── GraphCon.py datapre.py metrics_loss.py orbit_graph.py
├── experiment/tsipn_suite/
│   ├── config.py            # datasets, split, SEQ=24, PRED=12
│   ├── pairwise_model.py
│   └── scripts/
│       ├── train_multiseed.py
│       ├── train_uncertainty.py
│       ├── baselines_modern.py
│       ├── data_split.py
│       ├── run_calibration.py
│       ├── metrics_calibration.py
│       ├── dump_calibration_and_attn.py
│       ├── analyze_existing_exports.py
│       ├── run_conjunction_pc.py
│       ├── prepare_pairwise_labels.py
│       └── train_pairwise_pilot.py
├── data/
│   ├── stk_hpop_5s_prepared_d1/   # 7 single-day 04:00–08:00 UTC slices
│   ├── stk_hpop_5s_prepared/      # May 2024 multi-day concat
│   └── pairwise_labels/
├── 20240510/data_all.pkl          # legacy 510-node pickle (config key "510")
├── STK_reference_dataset/         # AdvCAT labels / run_meta
└── scripts/                       # ACP / docker launchers
```

Set the repo root before any command:

```bash
export GCNLSTM_ROOT="$(pwd)"
export PYTHONPATH="$GCNLSTM_ROOT:$GCNLSTM_ROOT/experiment/tsipn_suite:$GCNLSTM_ROOT/experiment/tsipn_suite/scripts"
```

Results default to `experiment/tsipn_suite/results/` (override with `RESULTS_DIR`).

## Data

Each `*_data_all.pkl` is a NumPy array `(N, T, 6)`:

| dim | meaning |
|---|---|
| `N` | satellites in that slice (163 or 161) |
| `T` | 2881 frames, **04:00–08:00 UTC**, \(\Delta t=5\) s |
| `6` | position (km) + velocity (km/s) |

`*_meta.json` has `norad_ids`, `t0`/`t1`, and `frame` (**J2000** in the meta files). Units are km / km/s. Residuals used in training are **Euler CV / CA**, not SGP4.

Paper main slices:

| `event_id` | config key | `N` |
|---|---|---|
| 2024-05-10 | `stk5s_20240510_d1` | 163 |
| 2023-11-02 | `stk5s_20231102_d1` | 163 |
| 2024-10-07 | `stk5s_20241007_d1` | 161 |

Also shipped: 2024-05-11, 2024-05-12, 2023-04-20, 2025-05-29. Individual pickles are 21–65 MB (under GitHub’s 100 MB file limit). Prefer **Git LFS** if you add checkpoints later.

## Experiment protocol

- Input: 24 residual frames (120 s). Forecast: 12 steps (60 s).
- Split: strict **60 / 20 / 20** time blocks, windows do not cross `train`/`val`/`test` (1692 / 541 / 540 windows on the 2881-frame slices).
- Graph: Euclidean Gaussian affinity, threshold `k=0.4` (`--graph eu`). `identity` / `prior` exist in code but were not the paper main table.
- Point forecast loss: decoded absolute PV MSE. Seed 0, Adam \(10^{-4}\), 800 epochs.
- Uncertainty: freeze stage-1 \(\mu\), train `GATLSTMunc` with **proper** position NLL (`loss.py`, no `abs`).
- **Do not** use the old `torch.abs` NLL; it flips the gradient when NLL is negative.

## Train

Point forecast (STAR-Net, 2024-05-10, 163 nodes):

```bash
python experiment/tsipn_suite/scripts/train_multiseed.py \
  --model starnet --dataset stk5s_20240510_d1 --nodes 163 \
  --seed 0 --epochs 800 --batch-size 16 --gpu 0 --graph eu
```

`--model` also accepts `lstm`, `gcnlstm`, `gwn`. Frozen-GAT GCN: `--model gcnlstm --graph gat` after a STAR-Net run has written `gat_adj.pt`.

Stage-2 covariance:

```bash
python experiment/tsipn_suite/scripts/train_uncertainty.py \
  --stage1-dir experiment/tsipn_suite/results/runs/starnet_stk5s_20240510_d1_n163_seed0_strict \
  --dataset stk5s_20240510_d1 --nodes 163 --batch-size 16 --gpu 0
```

ACP helpers (two-GPU queues): `scripts/acp_quick.sh`, `scripts/acp_run_all.sh`.

## Not included

Checkpoints and logged metrics are omitted on purpose. Re-run the commands above to reproduce. After training, `dump_calibration_and_attn.py` and `run_conjunction_pc.py` rebuild calibration / attention / Pc from the new `results/` tree.

`*_meta.json` records `frame: J2000`. Residuals and errors are computed in that pickle frame with no extra transform.
