# Reproduction checks for CALM's nonlinear simulation results

This repository contains two focused checks of the nonlinear synthetic results
reported in *Improving RCT-Based Treatment Effect Estimation Under Covariate
Mismatch via Calibrated Alignment*. The paper's abstract states that CALM-NN
"wins all 22 nonlinear-CATE settings by wide margins." The checks here use the
authors' data-generating process (DGP) and shipped result CSVs at one fixed
public commit.

The aim is narrow: determine what that reported comparison identifies. This
repository does not dispute the arithmetic ranking among the eight shipped
implementations, claim a universal ordering of methods, or make any inference
about author intent. The shipped CALM-NN values are read from the authors'
CSVs; only the two controls described below are recomputed.

## Why the new and shipped RMSE values are comparable

The upstream experiment worker generates one OS/RCT sample and one `tau_true`
array for each configuration and seed, obtains every method's prediction on
that RCT sample, and evaluates RMSE directly against the same `tau_true`. These
scripts reconstruct the authors' configurations and seed rule, call that same
DGP, and use the same RMSE definition. A line-level map to the pinned upstream
worker, metric, DGP, five sweep runners, and RACER implementation is in
[`PROVENANCE.md`](PROVENANCE.md#upstream-source-map).

Both scripts refuse to run unless the upstream checkout is at commit
`2d68dc6a914b6b9111872903c49fc7e413a5e888` with a clean working tree. Each
new row is joined to exactly one nonfailed shipped CALM-NN row with the same
sweep value and replicate number.

## Checks

### 1. Cross-fitted RCT constant

[`reproduce_rct_constant.py`](reproduce_rct_constant.py) estimates the RCT
average treatment effect on each training fold as

$$
\widehat\tau_{-k}
= \overline Y_{A=1,-k}-\overline Y_{A=-1,-k},
$$

then assigns that constant to the held-out fold. Cross-fitting is used so that,
like the upstream out-of-fold method predictions, a unit's outcome is not used
to construct its own prediction. It is an RCT-only, data-adaptive sanity
reference. It is not a heterogeneity learner and cannot recover CATE variation.

In the committed run, the constant has lower mean RMSE than the shipped
CALM-NN result in **20/22** reported sweep cells. This is a descriptive count,
not 22 independent hypothesis tests. Per-cell paired Student-t intervals and
all 20 replicate differences are included in the result CSVs. Eleven of the
22 intervals are entirely below zero; nine additional cells have a lower
constant mean but an interval containing zero.

### 2. Final-learner parity sensitivity

[`reproduce_final_learner_parity.py`](reproduce_final_learner_parity.py) copies
RACER's RCT-only construction through its cross-fitted ridge nuisance and
doubly robust pseudo-outcome, then replaces only RACER's final LASSO loop with
the exact `_fit_cate_mlp` helper from the CALM code. The related
[configuration issue](https://github.com/AsiaeeLab/calm-cate/issues/1) reports
that the shipped nonlinear outputs are numerically consistent with this
optional MLP path and inconsistent with the documented/default LASSO path; the
result metadata do not resolve the generating configuration.

This is **final-learner parity**, not full capacity matching. CALM and RACER
retain different upstream nuisance and pseudo-outcome constructions.

| RCT sample size | Shipped CALM-NN | RACER + same final MLP | Paired RACER − CALM |
|---:|---:|---:|---:|
| 100 | 0.7933 | 0.8175 | +0.0242 |
| 200 | 0.7979 | 0.7938 | −0.0041 |
| 500 | 0.6731 | 0.6287 | −0.0444 |
| 1,000 | 0.6558 | 0.5055 | −0.1503 |
| 2,000 | 0.5061 | 0.4407 | −0.0654 |

The paired 95% Student-t intervals include zero for `n_r=100`, `200`, and
`500`. They are entirely below zero for `n_r=1000` and `2000`. These are
unadjusted descriptive intervals across the 20 simulation replicates; the
shipped CALM side is not retrained here.

## Interpretation and limits

These checks do not establish that CALM lacks a useful estimand-preserving
augmentation idea. They show that the reported 22/22 ranking alone does not
isolate the benefit of calibrated alignment from the omission of a simple RCT
control and from the final-learner specification.

Both checks are post-hoc diagnostics conducted inside the authors' synthetic
DGP and RMSE metric. The oracle `tau_true` is used only for evaluation, not as
an input to either fitted control. These results audit what this benchmark can
support; they are not external validation of real-world performance.

The 22 entries are sweep cells from one simulation family, not independent
empirical studies. Five cells share the same nominal baseline parameter vector
across different sweeps but use setting-specific seed streams, so the 20/22
count should not be treated as independent confirmations.

The upstream target in these linear-measurement settings is the analytic RCT
CATE $\tau^r(U,Z)=E\{\tau_{\mathrm{unit}}\mid U,Z\}$, evaluated on the
generated RCT covariates. For the `tau_sin` sweep it contains

$$
a\sin\{\omega m(U,Z)\}\exp(-\omega^2\sigma^2/2).
$$

Thus increasing `tau_freq` changes both oscillation and marginal signal
amplitude. The sweep does not vary only functional complexity. This affects
cross-frequency attribution, not the within-cell arithmetic ranking, because
all methods in a given cell face the same target.

## Reproduce

Use Python 3.13 and the pinned packages below. The current environment
uses PyTorch 2.13.0 and reproduced the committed numerical results within
`1e-12` on Apple silicon. See [Provenance](PROVENANCE.md#committed-run) for
the package versions that generated the reference outputs.

```bash
git clone https://github.com/AsiaeeLab/calm-cate.git
git -C calm-cate checkout 2d68dc6a914b6b9111872903c49fc7e413a5e888

python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python reproduce_rct_constant.py --repo /path/to/calm-cate
python reproduce_final_learner_parity.py --repo /path/to/calm-cate
python verify_results.py
```

The full CPU run took under one minute on the recorded Apple-silicon system.
Both reproduction scripts leave the upstream checkout unchanged. Passing
`--replicates N` with `N<20` writes filenames ending in `_nN`, so a smoke test
does not overwrite the canonical 20-replicate outputs.

The committed numerical records are:

- [`results/rct_constant_summary.csv`](results/rct_constant_summary.csv)
- [`results/rct_constant_per_replicate.csv`](results/rct_constant_per_replicate.csv)
- [`results/final_learner_parity_summary.csv`](results/final_learner_parity_summary.csv)
- [`results/final_learner_parity_per_replicate.csv`](results/final_learner_parity_per_replicate.csv)

[`verify_results.py`](verify_results.py) independently reconstructs all summary
means and intervals from the per-replicate files, checks the stated numerical
counts and table, and checks file consistency against
[`SHA256SUMS`](SHA256SUMS). Exact run details are in
[`PROVENANCE.md`](PROVENANCE.md).

## Sources and licenses

- [Paper page in PMLR](https://proceedings.mlr.press/v337/asiaee26c.html)
- [Author repository at the audited commit](https://github.com/AsiaeeLab/calm-cate/tree/2d68dc6a914b6b9111872903c49fc7e413a5e888)
- [Default/optional final CATE learner code](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/src/methods/mosaic_nn.py#L955-L975)
- [Configuration provenance discussion](https://github.com/AsiaeeLab/calm-cate/issues/1)

The new reproduction code is released under the MIT License. Upstream-derived
portions and attribution are documented in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
