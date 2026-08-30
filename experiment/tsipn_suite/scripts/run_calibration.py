"""Compute coverage / ECE / NLL / sharpness from stage-2 pickles."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

ROOT = Path(os.environ.get("GCNLSTM_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite"))
sys.path.insert(0, str(ROOT / "experiment" / "tsipn_suite" / "scripts"))

from config import EXISTING_UNC, RESULTS  # noqa: E402
from metrics_calibration import mahalanobis_sq, reliability_curve, summarize_forecast  # noqa: E402


def load_pair(exp_dir: Path):
    mean = pickle.load(open(exp_dir / "1stageresult_0_test.pkl", "rb"))
    var_p = pickle.load(open(exp_dir / "2stageresult_0_test.pkl", "rb"))
    labels = pickle.load(open(exp_dir / "2stageresult_0_label.pkl", "rb"))
    if torch.is_tensor(mean):
        mean = mean.float().cpu()
    if torch.is_tensor(var_p):
        var_p = var_p.float().cpu()
    if torch.is_tensor(labels):
        labels = labels.float().cpu()
    n = min(mean.shape[0], var_p.shape[0], labels.shape[0])
    return mean[:n], var_p[:n], labels[:n]


def discover_runs(explicit: dict, runs_root: Path):
    found = dict(explicit)
    if runs_root.exists():
        for d in sorted(runs_root.iterdir()):
            if (d / "1stageresult_0_test.pkl").exists() and (d / "2stageresult_0_test.pkl").exists():
                found.setdefault(d.name, d)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=None, help="single stage-2 run directory")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.run_dir is not None:
        targets = {args.run_dir.name: args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir}
    else:
        targets = discover_runs(EXISTING_UNC, RESULTS / "runs")

    for tag, exp_dir in targets.items():
        if not (exp_dir / "1stageresult_0_test.pkl").exists():
            print(f"skip {tag}: missing pickles")
            continue
        mean, var_p, labels = load_pair(exp_dir)
        stats = summarize_forecast(labels, mean, var_p)
        stats["dataset"] = tag
        stats["exp_dir"] = str(exp_dir)
        rows.append(stats)
        print(tag, json.dumps({k: stats[k] for k in [
            "mean_error_m", "step12_error_m", "nll", "coverage_95", "coverage_ece"
        ]}, indent=2))

        md2 = mahalanobis_sq(labels, mean, var_p)
        qs, emp = reliability_curve(md2)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.plot(qs, emp, "o-", ms=3)
        ax.set_xlabel("Nominal coverage")
        ax.set_ylabel("Empirical coverage")
        ax.set_title(f"Reliability ({tag})")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / f"reliability_{tag}.png", dpi=200)
        fig.savefig(RESULTS / f"reliability_{tag}.pdf")
        plt.close(fig)

        import numpy as np
        from scipy.stats import chi2

        md = md2.reshape(-1).numpy()
        xs = np.sort(md)
        emp_cdf = np.arange(1, len(xs) + 1) / len(xs)
        theor = chi2.cdf(xs, df=3)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.plot(xs, emp_cdf, label="Empirical MD^2")
        ax.plot(xs, theor, "--", label=r"$\chi^2_3$")
        ax.set_xlabel("Mahalanobis$^2$")
        ax.set_ylabel("CDF")
        ax.legend()
        ax.set_title(f"MD calibration ({tag})")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / f"mahalanobis_cdf_{tag}.png", dpi=200)
        fig.savefig(RESULTS / f"mahalanobis_cdf_{tag}.pdf")
        plt.close(fig)

    df = pd.DataFrame(rows)
    out = RESULTS / "calibration_summary.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
