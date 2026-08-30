"""Strict time-block split utilities and leakage audit helpers."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class SampleMeta:
    sample_id: int
    start_t: int
    input_end_t: int
    forecast_end_t: int
    split: str
    event_id: str
    orbit_id: str = "constellation_162"


def time_block_boundaries(
    time_len: int,
    seq_len: int,
    pred_len: int,
    train_ratio: float = 0.60,
    valid_ratio: float = 0.20,
) -> Tuple[int, int, int]:
    """Return exclusive end indices for residual timeline (after res trim of 2)."""
    usable = time_len - 2
    train_end = int(np.floor(usable * train_ratio))
    valid_end = int(np.floor(usable * (train_ratio + valid_ratio)))
    return train_end, valid_end, usable


def assign_split_no_overlap(
    start_i: int,
    seq_len: int,
    pred_len: int,
    train_end: int,
    valid_end: int,
    usable: int,
) -> Optional[str]:
    """Assign split only if the full window lies inside one block."""
    input_end = start_i + seq_len
    forecast_end = start_i + seq_len + pred_len
    if forecast_end > usable:
        return None
    if forecast_end <= train_end:
        return "train"
    if start_i >= train_end and forecast_end <= valid_end:
        return "valid"
    if start_i >= valid_end and forecast_end <= usable:
        return "test"
    return None  # crosses boundary -> dropped


def build_sample_index(
    time_len: int,
    seq_len: int,
    pred_len: int,
    event_id: str,
    train_ratio: float = 0.60,
    valid_ratio: float = 0.20,
) -> List[SampleMeta]:
    train_end, valid_end, usable = time_block_boundaries(
        time_len, seq_len, pred_len, train_ratio, valid_ratio
    )
    metas: List[SampleMeta] = []
    sid = 0
    for i in range(usable - seq_len - pred_len):
        split = assign_split_no_overlap(i, seq_len, pred_len, train_end, valid_end, usable)
        if split is None:
            continue
        metas.append(
            SampleMeta(
                sample_id=sid,
                start_t=i,
                input_end_t=i + seq_len,
                forecast_end_t=i + seq_len + pred_len,
                split=split,
                event_id=event_id,
            )
        )
        sid += 1
    return metas


def legacy_overlap_split_index(
    time_len: int,
    seq_len: int,
    pred_len: int,
    train_prop: float = 0.8,
    valid_prop: float = 0.1,
) -> List[Tuple[int, str, int, int, int]]:
    """Reproduce current sliding-window index assignment (may leak across boundaries)."""
    usable = time_len - 2
    starts = list(range(usable - seq_len - pred_len))
    n = len(starts)
    train_index = int(np.floor(n * train_prop))
    valid_index = int(np.floor(n * (train_prop + valid_prop)))
    rows = []
    for k, i in enumerate(starts):
        if k < train_index:
            split = "train"
        elif k < valid_index:
            split = "valid"
        else:
            split = "test"
        rows.append((k, split, i, i + seq_len, i + seq_len + pred_len))
    return rows


def audit_time_overlap(rows: List[Tuple[int, str, int, int, int]]) -> Dict[str, float]:
    """Measure temporal overlap between train and test windows."""
    by_split: Dict[str, List[Tuple[int, int]]] = {"train": [], "valid": [], "test": []}
    for _, split, start, _, end in rows:
        by_split[split].append((start, end))

    def covered(intervals):
        s = set()
        for a, b in intervals:
            s.update(range(a, b))
        return s

    train_t = covered(by_split["train"])
    valid_t = covered(by_split["valid"])
    test_t = covered(by_split["test"])
    return {
        "train_timesteps": len(train_t),
        "valid_timesteps": len(valid_t),
        "test_timesteps": len(test_t),
        "train_valid_overlap": len(train_t & valid_t),
        "train_test_overlap": len(train_t & test_t),
        "valid_test_overlap": len(valid_t & test_t),
        "n_train_samples": len(by_split["train"]),
        "n_valid_samples": len(by_split["valid"]),
        "n_test_samples": len(by_split["test"]),
    }


def write_audit_csv(path: Path, metas: List[SampleMeta]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "sample_id",
                "start_time",
                "input_end_time",
                "forecast_end_time",
                "split",
                "event_id",
                "orbit_constellation_id",
            ]
        )
        for m in metas:
            w.writerow(
                [
                    m.sample_id,
                    m.start_t,
                    m.input_end_t,
                    m.forecast_end_t,
                    m.split,
                    m.event_id,
                    m.orbit_id,
                ]
            )


def subsample_nodes_preserve_planes(
    n_total: int,
    n_keep: int,
    n_planes: int = 6,
    seed: int = 0,
) -> np.ndarray:
    """Subsample satellites keeping orbital-plane proportions when possible."""
    rng = np.random.default_rng(seed)
    if n_keep >= n_total:
        return np.arange(n_total)
    plane_ids = np.arange(n_total) % n_planes
    per_plane = n_keep // n_planes
    rem = n_keep - per_plane * n_planes
    chosen = []
    for p in range(n_planes):
        idx = np.where(plane_ids == p)[0]
        take = per_plane + (1 if p < rem else 0)
        take = min(take, len(idx))
        chosen.append(rng.choice(idx, size=take, replace=False))
    out = np.sort(np.concatenate(chosen))
    if len(out) < n_keep:
        leftover = np.setdiff1d(np.arange(n_total), out)
        extra = rng.choice(leftover, size=n_keep - len(out), replace=False)
        out = np.sort(np.concatenate([out, extra]))
    return out
