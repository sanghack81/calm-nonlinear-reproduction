#!/usr/bin/env python3
"""Give RCT-only RACER the same final MLP helper used in the CALM code.

This is a final-learner parity sensitivity check, not a claim that every part
of the two estimators has been capacity-matched. It reads shipped CALM-NN RMSE
values and leaves the upstream checkout unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import types
from pathlib import Path

os.environ["MOSAIC_DEVICE"] = "cpu"
for thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[thread_variable] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402


UPSTREAM_COMMIT = "2d68dc6a914b6b9111872903c49fc7e413a5e888"

TIER4_BASE = {
    "n_o": 10_000,
    "n_r": 500,
    "p_z": 30,
    "p_u": 10,
    "p_v": 20,
    "d_true": 5,
    "sigma_v_sq": 0.1,
    "sigma_u_sq": 0.1,
    "latent_dim": 5,
    "latent_scale_u": 2.0,
    "latent_scale_v": 2.0,
    "signal_weight_z": 0.0,
    "signal_weight_v": 2.0,
    "signal_weight_u": 0.0,
    "measurement_type": "linear",
    "outcome_type": "tau_sin",
    "tau_strength": 2.0,
    "tau_freq": 1.5,
    "shift_type": "none",
    "shift_magnitude": 0.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Path to an upstream calm-cate checkout at the audited commit.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Directory for the two output CSV files.",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=20,
        help="Use upstream replicates 1 through N (default: all 20).",
    )
    return parser.parse_args()


def validate_repo(repo: Path) -> Path:
    repo = repo.expanduser().resolve()
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Cannot read a Git checkout at {repo}: {exc}") from exc
    if head != UPSTREAM_COMMIT:
        raise SystemExit(
            f"Expected upstream commit {UPSTREAM_COMMIT}, found {head}. "
            "Check out the audited commit before running this script."
        )
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if status:
        raise SystemExit(
            "The upstream checkout is not clean. Use a clean checkout so imported "
            "code and result CSVs are exactly those in the audited commit."
        )
    return repo


def stable_hash_int(text: str, digest_size: int = 4) -> int:
    """Match experiments.common._stable_hash_int without importing methods."""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=digest_size).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def seed_for(setting_name: str, value: object, replicate: int) -> int:
    return 10_000 * replicate + stable_hash_int(f"{setting_name}={value}") % 10_000


class _NoOpLogger:
    """Small compatibility shim for the upstream package's optional logger."""

    def remove(self, *args, **kwargs):
        return None

    def add(self, *args, **kwargs):
        return None

    def opt(self, *args, **kwargs):
        return self

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def install_loguru_shim() -> None:
    if "loguru" not in sys.modules:
        module = types.ModuleType("loguru")
        module.logger = _NoOpLogger()
        sys.modules["loguru"] = module


def shipped_rmse(frame: pd.DataFrame, n_r: int, replicate: int) -> float:
    required = {"n_r", "method", "replicate", "rmse", "method_failed"}
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"Missing required upstream CSV columns: {sorted(missing)}")
    selected = frame[
        frame["n_r"].eq(n_r)
        & frame["method"].eq("CALM-NN")
        & frame["replicate"].eq(replicate)
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one CALM-NN row for n_r={n_r}, replicate={replicate}; "
            f"found {len(selected)}."
        )
    if int(selected["method_failed"].iloc[0]) != 0:
        raise RuntimeError(
            f"The shipped CALM-NN row is marked failed for n_r={n_r}, "
            f"replicate={replicate}."
        )
    return float(selected["rmse"].iloc[0])


def main() -> None:
    args = parse_args()
    if not 1 <= args.replicates <= 20:
        raise SystemExit("--replicates must be between 1 and 20.")
    repo = validate_repo(args.repo)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    install_loguru_shim()
    sys.path.insert(0, str(repo))

    import torch  # noqa: PLC0415
    from src.dgp import generate_data  # noqa: PLC0415
    from src.methods.mosaic_nn import _fit_cate_mlp, _get_device  # noqa: PLC0415
    from src.utils import (  # noqa: PLC0415
        concat_uz,
        doubly_robust_pseudo,
        fit_arm_models,
        make_folds,
        predict_arm_models,
    )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    def racer_with_same_final_mlp(rct_data: dict, random_state: int) -> np.ndarray:
        features = concat_uz(rct_data)
        treatment = np.asarray(rct_data["A"])
        outcome = np.asarray(rct_data["Y"])
        folds = make_folds(len(outcome), n_folds=5, seed=random_state)
        pseudo = np.zeros(len(outcome), dtype=float)
        for fold, (train, valid) in enumerate(folds):
            models = fit_arm_models(
                features[train],
                treatment[train],
                outcome[train],
                kind="ridge",
                alpha=0.5,
                random_state=random_state + fold,
            )
            mu1, mu0 = predict_arm_models(models, features[valid])
            pseudo[valid] = doubly_robust_pseudo(
                outcome[valid],
                treatment[valid],
                mu1,
                mu0,
                p1=0.5,
            )

        device = _get_device(random_state=random_state)
        prediction = np.zeros(len(outcome), dtype=float)
        for fold, (train, valid) in enumerate(folds):
            prediction[valid] = _fit_cate_mlp(
                features[train],
                pseudo[train],
                features[valid],
                device=device,
                seed=random_state + 10_000 + fold,
            )
        return prediction

    shipped = pd.read_csv(repo / "results" / "csvs" / "tier4_sample_size.csv")
    rows: list[dict] = []
    for n_r in (100, 200, 500, 1000, 2000):
        config = {**TIER4_BASE, "n_r": n_r}
        for replicate in range(1, args.replicates + 1):
            seed = seed_for("n_r", n_r, replicate)
            _, rct_data, tau_true, _ = generate_data(seed=seed, **config)
            prediction = racer_with_same_final_mlp(rct_data, seed)
            racer_rmse = float(
                np.sqrt(np.mean((prediction - np.asarray(tau_true)) ** 2))
            )
            calm_rmse = shipped_rmse(shipped, n_r, replicate)
            rows.append(
                {
                    "n_r": n_r,
                    "replicate": replicate,
                    "seed": seed,
                    "shipped_calm_nn_rmse": calm_rmse,
                    "racer_same_final_mlp_rmse": racer_rmse,
                    "racer_minus_calm": racer_rmse - calm_rmse,
                    "racer_lower_rmse": racer_rmse < calm_rmse,
                }
            )

    per_replicate = pd.DataFrame(rows)
    summary_rows: list[dict] = []
    for n_r, group in per_replicate.groupby("n_r", sort=False):
        gap = group["racer_minus_calm"].to_numpy(dtype=float)
        if len(gap) > 1:
            standard_error = float(gap.std(ddof=1) / np.sqrt(len(gap)))
            margin = float(student_t.ppf(0.975, df=len(gap) - 1) * standard_error)
        else:
            standard_error = float("nan")
            margin = float("nan")
        mean_gap = float(gap.mean())
        summary_rows.append(
            {
                "n_r": n_r,
                "replicates": len(group),
                "shipped_calm_nn_mean_rmse": group["shipped_calm_nn_rmse"].mean(),
                "racer_same_final_mlp_mean_rmse": group[
                    "racer_same_final_mlp_rmse"
                ].mean(),
                "paired_mean_racer_minus_calm": mean_gap,
                "paired_gap_standard_error": standard_error,
                "paired_gap_95pct_ci_low": mean_gap - margin,
                "paired_gap_95pct_ci_high": mean_gap + margin,
                "racer_replicate_wins": int(group["racer_lower_rmse"].sum()),
            }
        )
    summary = pd.DataFrame(summary_rows)

    suffix = "" if args.replicates == 20 else f"_n{args.replicates}"
    per_path = output_dir / f"final_learner_parity_per_replicate{suffix}.csv"
    summary_path = output_dir / f"final_learner_parity_summary{suffix}.csv"
    per_replicate.to_csv(per_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    print(f"\nWrote {per_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
