#!/usr/bin/env python3
"""Align STK AdvCAT conjunction labels to GAT-LSTM sliding-window forecast origins.

Reads STK_reference_dataset CSV labels + stk_hpop_5s_prepared meta/time axis,
and emits per-(sample, pair) supervision for Pairwise Conjunction Head training:

  tau_ref_s      time-to-TCA relative to forecast origin (seconds)
  d_min_ref_m    minimum range from STK (meters)
  pc_ref         continuous STK analytic Pc
  y_scr          1[pc_ref >= pc_threshold]
  has_event      True if a conjunction event has TCA inside the forecast horizon

Example
-------
  python experiment/tsipn_suite/scripts/prepare_pairwise_labels.py \\
      --event 20240510_0512 \\
      --pc-threshold 1e-5
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("GCNLSTM_ROOT", Path(__file__).resolve().parents[3]))
STK_LABELS = ROOT / "STK_reference_dataset" / "labels"
STK_SCAN = ROOT / "STK_reference_dataset" / "config" / "close_pairs_scan.csv"
PREPARED = ROOT / "data" / "stk_hpop_5s_prepared"
DEFAULT_OUT = ROOT / "data" / "pairwise_labels"

# Keep in sync with experiment/tsipn_suite/config.py
SEQ_LEN = 24
PRED_LEN = 12
STEP_S = 5.0
TRAIN_RATIO = 0.60
VALID_RATIO = 0.20
LABEL_GAP = 2  # GAT-LSTM labels start at i + seq_len + 2 on raw timeline


@dataclass
class SampleRow:
    sample_id: int
    start_t: int
    split: str
    t0_unix: float
    horizon_end_unix: float
    t0_iso: str
    horizon_end_iso: str


def _import_split_helpers():
    import sys

    suite = ROOT / "experiment" / "tsipn_suite" / "scripts"
    if str(suite) not in sys.path:
        sys.path.insert(0, str(suite))
    from data_split import assign_split_no_overlap, time_block_boundaries

    return assign_split_no_overlap, time_block_boundaries


def load_ephemeris_meta(event_id: str, prepared_dir: Path) -> dict:
    meta_path = prepared_dir / f"event_{event_id}_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)
    return json.loads(meta_path.read_text())


def build_raw_times(meta: dict) -> pd.DatetimeIndex:
    t0 = pd.Timestamp(meta["t0"])
    if t0.tzinfo is None:
        t0 = t0.tz_localize("UTC")
    else:
        t0 = t0.tz_convert("UTC")
    n_times = int(meta["n_times"])
    step_s = float(meta.get("step_s", STEP_S))
    return pd.date_range(t0, periods=n_times, freq=pd.Timedelta(seconds=step_s))


def load_conjunction_labels(labels_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    for col in ("analysis_start", "analysis_stop", "tca_ref", "time_in", "time_out"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def load_pair_list(mode: str, events: pd.DataFrame, scan_csv: Path) -> list[tuple[int, int]]:
    if mode == "scan":
        scan = pd.read_csv(scan_csv)
        pairs = {
            tuple(sorted((int(a), int(b))))
            for a, b in zip(scan["norad_a"], scan["norad_b"])
        }
        return sorted(pairs)

    if mode == "labeled":
        pairs = {
            tuple(sorted((int(r.primary_id), int(r.secondary_id))))
            for _, r in events.iterrows()
        }
        return sorted(pairs)

    raise ValueError(f"unknown pair mode: {mode}")


def norad_to_index(norad_ids: list[int]) -> dict[int, int]:
    return {int(n): i for i, n in enumerate(norad_ids)}


def iter_sample_starts(
    time_len_raw: int,
    seq_len: int,
    pred_len: int,
    event_id: str,
    segment_len: Optional[int],
    reject_day_gap: bool,
) -> Iterable[tuple[int, str]]:
    assign_split, block_bounds = _import_split_helpers()
    train_end, valid_end, usable = block_bounds(
        time_len_raw, seq_len, pred_len, TRAIN_RATIO, VALID_RATIO
    )
    max_start = usable - seq_len - pred_len
    need = seq_len + pred_len + LABEL_GAP if reject_day_gap else seq_len + pred_len

    for i in range(max_start + 1):
        split = assign_split(i, seq_len, pred_len, train_end, valid_end, usable)
        if split is None:
            continue
        if segment_len and segment_len > 0 and reject_day_gap:
            if (i % segment_len) + need > segment_len:
                continue
        yield i, split


def horizon_bounds(
    times: pd.DatetimeIndex,
    start_t: int,
    seq_len: int,
    pred_len: int,
    origin_mode: str,
    horizon_mode: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if origin_mode == "last_input":
        t0 = times[start_t + seq_len - 1]
    elif origin_mode == "first_label":
        t0 = times[start_t + seq_len + LABEL_GAP]
    else:
        raise ValueError(origin_mode)

    if horizon_mode == "from_origin":
        horizon_end = t0 + pd.Timedelta(seconds=pred_len * STEP_S)
    elif horizon_mode == "label_window":
        first_label = start_t + seq_len + LABEL_GAP
        last_label = start_t + seq_len + LABEL_GAP + pred_len - 1
        t0 = times[first_label]
        horizon_end = times[last_label]
    else:
        raise ValueError(horizon_mode)

    return t0, horizon_end


def build_pair_event_index(events: pd.DataFrame) -> dict[tuple[int, int], pd.DataFrame]:
    """Group STK events by unordered NORAD pair, sorted by TCA."""
    idx: dict[tuple[int, int], pd.DataFrame] = {}
    prim = events["primary_id"].to_numpy(dtype=np.int64)
    sec = events["secondary_id"].to_numpy(dtype=np.int64)
    keys = np.stack([np.minimum(prim, sec), np.maximum(prim, sec)], axis=1)
    for pair_tuple in {tuple(k) for k in keys}:
        a, b = pair_tuple
        mask = ((prim == a) & (sec == b)) | ((prim == b) & (sec == a))
        sub = events.loc[mask].sort_values("tca_ref")
        idx[pair_tuple] = sub
    return idx


def match_event_in_horizon_indexed(
    sub: Optional[pd.DataFrame],
    t0: pd.Timestamp,
    horizon_end: pd.Timestamp,
    pick: str,
) -> Optional[pd.Series]:
    if sub is None or sub.empty:
        return None
    tca_ns = sub["tca_ref"].astype("int64").to_numpy()
    t0_ns = t0.value
    end_ns = horizon_end.value
    lo = int(np.searchsorted(tca_ns, t0_ns, side="left"))
    hi = int(np.searchsorted(tca_ns, end_ns, side="right"))
    if hi <= lo:
        return None
    window = sub.iloc[lo:hi]
    if pick == "closest":
        return window.loc[window["min_range_ref_m"].idxmin()]
    if pick == "earliest":
        return window.iloc[0]
    if pick == "max_pc":
        return window.loc[window["pc_ref_analytic"].idxmax()]
    raise ValueError(pick)


def build_labels(
    events: pd.DataFrame,
    times: pd.DatetimeIndex,
    norad_ids: list[int],
    pairs: list[tuple[int, int]],
    seq_len: int,
    pred_len: int,
    event_id: str,
    segment_len: Optional[int],
    pc_threshold: float,
    origin_mode: str,
    horizon_mode: str,
    pick: str,
    reject_day_gap: bool,
) -> tuple[list[SampleRow], dict[str, np.ndarray], dict]:
    n_idx = norad_to_index(norad_ids)
    missing = sorted({n for p in pairs for n in p if n not in n_idx})
    if missing:
        raise RuntimeError(f"pairs reference NORAD ids absent from ephemeris meta: {missing[:10]}")

    pair_norad = np.asarray(pairs, dtype=np.int32)
    pair_i = np.asarray([n_idx[a] for a, _ in pairs], dtype=np.int16)
    pair_j = np.asarray([n_idx[b] for _, b in pairs], dtype=np.int16)

    pair_events = build_pair_event_index(events)

    samples: list[SampleRow] = []
    starts: list[tuple[int, str]] = list(
        iter_sample_starts(
            len(times),
            seq_len,
            pred_len,
            event_id,
            segment_len,
            reject_day_gap,
        )
    )
    n_samples = len(starts)
    n_pairs = len(pairs)

    tau = np.full((n_samples, n_pairs), np.nan, dtype=np.float32)
    d_min = np.full((n_samples, n_pairs), np.nan, dtype=np.float32)
    pc = np.zeros((n_samples, n_pairs), dtype=np.float64)
    y_scr = np.zeros((n_samples, n_pairs), dtype=np.uint8)
    has_event = np.zeros((n_samples, n_pairs), dtype=np.bool_)
    start_t_arr = np.zeros(n_samples, dtype=np.int32)
    split_arr = np.empty(n_samples, dtype=object)

    for sid, (start_t, split) in enumerate(starts):
        t0, horizon_end = horizon_bounds(
            times, start_t, seq_len, pred_len, origin_mode, horizon_mode
        )
        start_t_arr[sid] = start_t
        split_arr[sid] = split
        samples.append(
            SampleRow(
                sample_id=sid,
                start_t=start_t,
                split=split,
                t0_unix=t0.timestamp(),
                horizon_end_unix=horizon_end.timestamp(),
                t0_iso=t0.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                horizon_end_iso=horizon_end.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            )
        )

        for pid, (na, nb) in enumerate(pairs):
            row = match_event_in_horizon_indexed(
                pair_events.get((na, nb)),
                t0,
                horizon_end,
                pick,
            )
            if row is None:
                continue
            has_event[sid, pid] = True
            tau[sid, pid] = (row["tca_ref"] - t0).total_seconds()
            d_min[sid, pid] = float(row["min_range_ref_m"])
            pc[sid, pid] = float(row["pc_ref_analytic"])
            y_scr[sid, pid] = np.uint8(pc[sid, pid] >= pc_threshold)

    arrays = {
        "start_t": start_t_arr,
        "split": split_arr,
        "tau_ref_s": tau,
        "d_min_ref_m": d_min,
        "pc_ref": pc,
        "y_scr": y_scr,
        "has_event": has_event,
        "pair_norad": pair_norad,
        "pair_i": pair_i,
        "pair_j": pair_j,
        "norad_ids": np.asarray(norad_ids, dtype=np.int32),
    }
    stats = {
        "n_samples": n_samples,
        "n_pairs": n_pairs,
        "n_hits": int(has_event.sum()),
        "hit_rate": float(has_event.mean()) if n_samples and n_pairs else 0.0,
        "positive_rate": float(y_scr.mean()) if n_samples and n_pairs else 0.0,
        "split_counts": {
            s: int((split_arr == s).sum()) for s in ("train", "valid", "test")
        },
    }
    return samples, arrays, stats


def save_outputs(
    out_dir: Path,
    event_id: str,
    samples: list[SampleRow],
    arrays: dict[str, np.ndarray],
    meta: dict,
    args: argparse.Namespace,
    stats: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"event_{event_id}"

    np.savez_compressed(
        f"{prefix}_pairwise.npz",
        **{k: v for k, v in arrays.items() if k != "split"},
        split=np.asarray(arrays["split"], dtype=str),
    )

    sample_df = pd.DataFrame([asdict(s) for s in samples])
    sample_df.to_csv(f"{prefix}_samples.csv", index=False)

    payload = {
        "event_id": event_id,
        "labels_csv": str(args.labels_csv),
        "ephemeris_meta": str(args.prepared_dir / f"event_{event_id}_meta.json"),
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "step_s": STEP_S,
        "label_gap": LABEL_GAP,
        "pc_threshold": args.pc_threshold,
        "origin_mode": args.origin_mode,
        "horizon_mode": args.horizon_mode,
        "event_pick": args.event_pick,
        "pair_mode": args.pair_mode,
        "reject_day_gap": args.reject_day_gap,
        "stats": stats,
        "fields": {
            "tau_ref_s": "seconds from forecast origin to STK TCA",
            "d_min_ref_m": "STK min_range_ref_m (meters)",
            "pc_ref": "STK pc_ref_analytic",
            "y_scr": f"uint8, 1 if pc_ref >= {args.pc_threshold}",
            "has_event": "True if conjunction TCA falls inside forecast horizon",
        },
        **meta,
    }
    Path(f"{prefix}_meta.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({"out": str(prefix), **stats}, indent=2))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--event", default="20240510_0512")
    ap.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="STK conjunction CSV (default: STK_reference_dataset/labels/full_constellation_{event}_labels.csv)",
    )
    ap.add_argument("--prepared-dir", type=Path, default=PREPARED)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--pair-mode", choices=("labeled", "scan"), default="labeled")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--pred-len", type=int, default=PRED_LEN)
    ap.add_argument("--pc-threshold", type=float, default=1e-5)
    ap.add_argument(
        "--origin-mode",
        choices=("last_input", "first_label"),
        default="last_input",
        help="forecast origin t0 on raw timeline",
    )
    ap.add_argument(
        "--horizon-mode",
        choices=("from_origin", "label_window"),
        default="from_origin",
        help="horizon end for matching STK TCA events",
    )
    ap.add_argument(
        "--event-pick",
        choices=("closest", "earliest", "max_pc"),
        default="closest",
        help="when multiple STK events fall in horizon, which to keep",
    )
    ap.add_argument(
        "--reject-day-gap",
        dest="reject_day_gap",
        action="store_true",
        default=True,
        help="drop windows crossing concatenated 04:00-08:00 day seams (default: on)",
    )
    ap.add_argument(
        "--no-reject-day-gap",
        dest="reject_day_gap",
        action="store_false",
        help="keep windows that cross day seams",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    labels_csv = args.labels_csv or (
        STK_LABELS / f"full_constellation_{args.event}_labels.csv"
    )
    if not labels_csv.exists():
        raise FileNotFoundError(
            f"labels not found: {labels_csv}\n"
            "Only event_20240510_0512 STK labels exist in STK_reference_dataset/."
        )

    ephem_meta = load_ephemeris_meta(args.event, args.prepared_dir)
    times = build_raw_times(ephem_meta)
    events = load_conjunction_labels(labels_csv)
    pairs = load_pair_list(args.pair_mode, events, STK_SCAN)
    segment_len = ephem_meta.get("segment_len")

    samples, arrays, stats = build_labels(
        events=events,
        times=times,
        norad_ids=[int(x) for x in ephem_meta["norad_ids"]],
        pairs=pairs,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        event_id=args.event,
        segment_len=int(segment_len) if segment_len else None,
        pc_threshold=args.pc_threshold,
        origin_mode=args.origin_mode,
        horizon_mode=args.horizon_mode,
        pick=args.event_pick,
        reject_day_gap=args.reject_day_gap,
    )

    save_outputs(
        args.out_dir,
        args.event,
        samples,
        arrays,
        {
            "n_times": len(times),
            "t0": str(times[0]),
            "t1": str(times[-1]),
            "segment_len": segment_len,
        },
        args,
        stats,
    )


if __name__ == "__main__":
    main()
