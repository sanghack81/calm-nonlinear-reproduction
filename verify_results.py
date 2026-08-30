#!/usr/bin/env python3
"""Verify committed row counts, aggregations, README claims, and checksums."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"{label}: expected {expected}, found {actual}")


def verify_constant() -> None:
    per = pd.read_csv(RESULTS / "rct_constant_per_replicate.csv", dtype={"setting_value": str})
    summary = pd.read_csv(RESULTS / "rct_constant_summary.csv", dtype={"setting_value": str})
    require(len(per) == 440, f"constant per-replicate row count is {len(per)}, not 440")
    require(len(summary) == 22, f"constant summary row count is {len(summary)}, not 22")
    require(
        not per.duplicated(["sweep", "setting_name", "setting_value", "replicate"]).any(),
        "constant results contain duplicate replicate keys",
    )
    numeric = [
        "replicate",
        "seed",
        "shipped_calm_nn_rmse",
        "rct_constant_rmse",
        "constant_minus_calm",
    ]
    require(np.isfinite(per[numeric].to_numpy(dtype=float)).all(), "constant results are not finite")
    require(
        np.allclose(
            per["constant_minus_calm"],
            per["rct_constant_rmse"] - per["shipped_calm_nn_rmse"],
            rtol=1e-12,
            atol=1e-12,
        ),
        "constant per-replicate gap identity differs",
    )
    require(
        np.array_equal(
            per["rct_constant_lower_rmse"].to_numpy(dtype=bool),
            (per["rct_constant_rmse"] < per["shipped_calm_nn_rmse"]).to_numpy(),
        ),
        "constant per-replicate win indicators differ",
    )

    for _, row in summary.iterrows():
        group = per[
            per["sweep"].eq(row["sweep"])
            & per["setting_name"].eq(row["setting_name"])
            & per["setting_value"].eq(row["setting_value"])
        ]
        label = f"{row['setting_name']}={row['setting_value']}"
        require(len(group) == 20, f"{label} has {len(group)} replicates, not 20")
        require(set(group["replicate"]) == set(range(1, 21)), f"{label} replicate IDs differ")
        calm = float(group["shipped_calm_nn_rmse"].mean())
        constant = float(group["rct_constant_rmse"].mean())
        gap = group["constant_minus_calm"].to_numpy(dtype=float)
        mean_gap = float(gap.mean())
        se = float(gap.std(ddof=1) / np.sqrt(len(gap)))
        margin = float(student_t.ppf(0.975, df=len(gap) - 1) * se)
        close(calm, row["shipped_calm_nn_mean_rmse"], f"{label} CALM mean")
        close(constant, row["rct_constant_mean_rmse"], f"{label} constant mean")
        close(mean_gap, row["mean_constant_minus_calm"], f"{label} paired gap")
        close(se, row["paired_gap_standard_error"], f"{label} paired SE")
        close(mean_gap - margin, row["paired_gap_95pct_ci_low"], f"{label} CI low")
        close(mean_gap + margin, row["paired_gap_95pct_ci_high"], f"{label} CI high")
        require(
            bool(row["rct_constant_lower_mean_rmse"]) == (constant < calm),
            f"{label} lower-mean indicator differs",
        )
        require(
            int(row["rct_constant_replicate_wins"])
            == int(group["rct_constant_lower_rmse"].sum()),
            f"{label} replicate-win count differs",
        )

    wins = int(summary["rct_constant_lower_mean_rmse"].sum())
    require(wins == 20, f"constant lower-mean count is {wins}, not 20")


def verify_parity() -> None:
    per = pd.read_csv(RESULTS / "final_learner_parity_per_replicate.csv")
    summary = pd.read_csv(RESULTS / "final_learner_parity_summary.csv")
    require(len(per) == 100, f"parity per-replicate row count is {len(per)}, not 100")
    require(len(summary) == 5, f"parity summary row count is {len(summary)}, not 5")
    require(not per.duplicated(["n_r", "replicate"]).any(), "parity results contain duplicate keys")
    numeric = [
        "n_r",
        "replicate",
        "seed",
        "shipped_calm_nn_rmse",
        "racer_same_final_mlp_rmse",
        "racer_minus_calm",
    ]
    require(np.isfinite(per[numeric].to_numpy(dtype=float)).all(), "parity results are not finite")
    require(
        np.allclose(
            per["racer_minus_calm"],
            per["racer_same_final_mlp_rmse"] - per["shipped_calm_nn_rmse"],
            rtol=1e-12,
            atol=1e-12,
        ),
        "parity per-replicate gap identity differs",
    )
    require(
        np.array_equal(
            per["racer_lower_rmse"].to_numpy(dtype=bool),
            (per["racer_same_final_mlp_rmse"] < per["shipped_calm_nn_rmse"]).to_numpy(),
        ),
        "parity per-replicate win indicators differ",
    )

    for _, row in summary.iterrows():
        n_r = int(row["n_r"])
        group = per[per["n_r"].eq(n_r)]
        require(len(group) == 20, f"n_r={n_r} has {len(group)} replicates, not 20")
        require(set(group["replicate"]) == set(range(1, 21)), f"n_r={n_r} replicate IDs differ")
        calm = float(group["shipped_calm_nn_rmse"].mean())
        racer = float(group["racer_same_final_mlp_rmse"].mean())
        gap = group["racer_minus_calm"].to_numpy(dtype=float)
        mean_gap = float(gap.mean())
        se = float(gap.std(ddof=1) / np.sqrt(len(gap)))
        margin = float(student_t.ppf(0.975, df=len(gap) - 1) * se)
        close(calm, row["shipped_calm_nn_mean_rmse"], f"n_r={n_r} CALM mean")
        close(racer, row["racer_same_final_mlp_mean_rmse"], f"n_r={n_r} RACER mean")
        close(mean_gap, row["paired_mean_racer_minus_calm"], f"n_r={n_r} paired gap")
        close(se, row["paired_gap_standard_error"], f"n_r={n_r} paired SE")
        close(mean_gap - margin, row["paired_gap_95pct_ci_low"], f"n_r={n_r} CI low")
        close(mean_gap + margin, row["paired_gap_95pct_ci_high"], f"n_r={n_r} CI high")
        require(
            int(row["racer_replicate_wins"]) == int(group["racer_lower_rmse"].sum()),
            f"n_r={n_r} replicate-win count differs",
        )


def verify_readme() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    require("**20/22**" in readme, "README is missing the checked 20/22 count")
    constant = pd.read_csv(RESULTS / "rct_constant_summary.csv")
    below_zero = int((constant["paired_gap_95pct_ci_high"] < 0).sum())
    require(below_zero == 11, f"constant intervals below zero: {below_zero}, not 11")
    additional = int(
        (
            constant["rct_constant_lower_mean_rmse"]
            & (constant["paired_gap_95pct_ci_high"] >= 0)
        ).sum()
    )
    require(additional == 9, f"additional constant mean wins: {additional}, not 9")
    require(
        "Eleven of the\n22 intervals are entirely below zero" in readme,
        "README is missing the checked constant-interval count",
    )
    require(
        "nine additional cells have a lower\nconstant mean" in readme,
        "README is missing the checked additional constant-win count",
    )
    summary = pd.read_csv(RESULTS / "final_learner_parity_summary.csv")
    contains_zero = set(
        summary.loc[
            (summary["paired_gap_95pct_ci_low"] <= 0)
            & (summary["paired_gap_95pct_ci_high"] >= 0),
            "n_r",
        ].astype(int)
    )
    below_zero_sizes = set(
        summary.loc[summary["paired_gap_95pct_ci_high"] < 0, "n_r"].astype(int)
    )
    require(contains_zero == {100, 200, 500}, f"parity zero-containing intervals: {contains_zero}")
    require(below_zero_sizes == {1000, 2000}, f"parity below-zero intervals: {below_zero_sizes}")
    require(
        "include zero for `n_r=100`, `200`, and\n`500`" in readme,
        "README parity zero-containing interval claim differs",
    )
    require(
        "below zero for `n_r=1000` and `2000`" in readme,
        "README parity below-zero interval claim differs",
    )
    for _, row in summary.iterrows():
        n_r = f"{int(row['n_r']):,}"
        calm = f"{row['shipped_calm_nn_mean_rmse']:.4f}"
        racer = f"{row['racer_same_final_mlp_mean_rmse']:.4f}"
        gap = f"{row['paired_mean_racer_minus_calm']:+.4f}".replace("-", "−")
        expected = f"| {n_r} | {calm} | {racer} | {gap} |"
        require(expected in readme, f"README table row differs: {expected}")


def verify_checksums() -> None:
    manifest = ROOT / "SHA256SUMS"
    listed: set[str] = set()
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        expected, relative = raw_line.split(maxsplit=1)
        relative = relative.strip()
        listed.add(relative)
        path = ROOT / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == expected, f"checksum mismatch: {relative}")
    expected_files = {
        ".gitignore",
        ".python-version",
        "LICENSE",
        "PROVENANCE.md",
        "README.md",
        "THIRD_PARTY_NOTICES.md",
        "requirements.txt",
        "reproduce_final_learner_parity.py",
        "reproduce_rct_constant.py",
        "verify_results.py",
        "results/final_learner_parity_per_replicate.csv",
        "results/final_learner_parity_summary.csv",
        "results/rct_constant_per_replicate.csv",
        "results/rct_constant_summary.csv",
    }
    require(listed == expected_files, "SHA256SUMS file list differs from the public artifact set")


def main() -> None:
    verify_constant()
    verify_parity()
    verify_readme()
    verify_checksums()
    print("All committed result, README, and checksum checks passed.")


if __name__ == "__main__":
    main()
