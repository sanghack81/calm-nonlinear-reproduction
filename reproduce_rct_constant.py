#!/usr/bin/env python3
"""Recompute a cross-fitted RCT constant for CALM's 22 nonlinear cells.

The script reads the CALM-NN RMSE values shipped by the upstream repository and
generates only the data needed for the RCT-only reference. It does not modify
the upstream checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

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
from sklearn.model_selection import KFold  # noqa: E402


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

SWEEPS = (
    ("tier4_tau_nonlinearity.csv", "tau_freq", (0.5, 1.0, 1.5, 2.0)),
    ("tier4_sample_size.csv", "n_r", (100, 200, 500, 1000, 2000)),
    ("tier4_signal_weight_z.csv", "signal_weight_z", (0.0, 0.5, 1.0, 1.5, 2.0)),
    ("tier4_latent_scale.csv", "latent_scale_u", (0.5, 1.0, 2.0, 3.0, 4.0)),
    ("tier4_cate_form.csv", "outcome_type", ("tau_sin", "tau_quad", "tau_abs")),
)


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


def setting_mask(series: pd.Series, value: object) -> pd.Series:
    if isinstance(value, str):
        return series.astype(str).eq(value)
    numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return pd.Series(np.isclose(numeric, float(value)), index=series.index)


def shipped_rmse(
    frame: pd.DataFrame,
    setting_name: str,
    value: object,
    replicate: int,
) -> float:
    required = {setting_name, "method", "replicate", "rmse", "method_failed"}
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"Missing required upstream CSV columns: {sorted(missing)}")
    selected = frame[
        setting_mask(frame[setting_name], value)
        & frame["method"].eq("CALM-NN")
        & frame["replicate"].eq(replicate)
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one CALM-NN row for {setting_name}={value}, "
            f"replicate={replicate}; found {len(selected)}."
        )
    if int(selected["method_failed"].iloc[0]) != 0:
        raise RuntimeError(
            f"The shipped CALM-NN row is marked failed for {setting_name}={value}, "
            f"replicate={replicate}."
        )
    return float(selected["rmse"].iloc[0])


def cross_fitted_constant_rmse(
    rct_data: dict,
    tau_true: np.ndarray,
    seed: int,
) -> float:
    treatment = np.asarray(rct_data["A"])
    outcome = np.asarray(rct_data["Y"])
    prediction = np.zeros(len(outcome), dtype=float)
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    for train, valid in folds.split(np.arange(len(outcome))):
        treated = outcome[train][treatment[train] == 1]
        control = outcome[train][treatment[train] == -1]
        if len(treated) == 0 or len(control) == 0:
            raise RuntimeError("A training fold contains only one treatment arm.")
        prediction[valid] = float(treated.mean() - control.mean())
    return float(np.sqrt(np.mean((prediction - np.asarray(tau_true)) ** 2)))


def main() -> None:
    args = parse_args()
    if not 1 <= args.replicates <= 20:
        raise SystemExit("--replicates must be between 1 and 20.")
    repo = validate_repo(args.repo)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(repo))
    from src.dgp import generate_data  # noqa: PLC0415

    rows: list[dict] = []
    for filename, setting_name, values in SWEEPS:
        shipped = pd.read_csv(repo / "results" / "csvs" / filename)
        for value in values:
            config = {**TIER4_BASE, setting_name: value}
            for replicate in range(1, args.replicates + 1):
                seed = seed_for(setting_name, value, replicate)
                _, rct_data, tau_true, _ = generate_data(seed=seed, **config)
                calm_rmse = shipped_rmse(
                    shipped, setting_name, value, replicate
                )
                constant_rmse = cross_fitted_constant_rmse(
                    rct_data, tau_true, seed
                )
                rows.append(
                    {
                        "sweep": filename.removesuffix(".csv"),
                        "setting_name": setting_name,
                        "setting_value": value,
                        "replicate": replicate,
                        "seed": seed,
                        "shipped_calm_nn_rmse": calm_rmse,
                        "rct_constant_rmse": constant_rmse,
                        "constant_minus_calm": constant_rmse - calm_rmse,
                        "rct_constant_lower_rmse": constant_rmse < calm_rmse,
                    }
                )

    per_replicate = pd.DataFrame(rows)
    summary_rows: list[dict] = []
    for keys, group in per_replicate.groupby(
        ["sweep", "setting_name", "setting_value"], sort=False
    ):
        sweep, setting_name, setting_value = keys
        gap = group["constant_minus_calm"].to_numpy(dtype=float)
        if len(gap) > 1:
            standard_error = float(gap.std(ddof=1) / np.sqrt(len(gap)))
            margin = float(student_t.ppf(0.975, df=len(gap) - 1) * standard_error)
        else:
            standard_error = float("nan")
            margin = float("nan")
        mean_gap = float(gap.mean())
        summary_rows.append(
            {
                "sweep": sweep,
                "setting_name": setting_name,
                "setting_value": setting_value,
                "replicates": len(group),
                "shipped_calm_nn_mean_rmse": group["shipped_calm_nn_rmse"].mean(),
                "rct_constant_mean_rmse": group["rct_constant_rmse"].mean(),
                "mean_constant_minus_calm": mean_gap,
                "paired_gap_standard_error": standard_error,
                "paired_gap_95pct_ci_low": mean_gap - margin,
                "paired_gap_95pct_ci_high": mean_gap + margin,
                "rct_constant_lower_mean_rmse": (
                    group["rct_constant_rmse"].mean()
                    < group["shipped_calm_nn_rmse"].mean()
                ),
                "rct_constant_replicate_wins": int(
                    group["rct_constant_lower_rmse"].sum()
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)

    suffix = "" if args.replicates == 20 else f"_n{args.replicates}"
    per_path = output_dir / f"rct_constant_per_replicate{suffix}.csv"
    summary_path = output_dir / f"rct_constant_summary{suffix}.csv"
    per_replicate.to_csv(per_path, index=False)
    summary.to_csv(summary_path, index=False)

    mean_wins = int(summary["rct_constant_lower_mean_rmse"].sum())
    print(summary.to_string(index=False))
    print(f"\nRCT constant has lower mean RMSE in {mean_wins}/{len(summary)} cells.")
    print(f"Wrote {per_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
