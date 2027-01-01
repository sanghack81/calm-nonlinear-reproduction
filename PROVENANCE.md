# Provenance

## Fixed upstream source

- Repository: <https://github.com/AsiaeeLab/calm-cate>
- Commit: `2d68dc6a914b6b9111872903c49fc7e413a5e888`
- Paper: <https://proceedings.mlr.press/v337/asiaee26c.html>
- Global experiment seed: `0`, the upstream default
- Shipped replicate range: `1` through `20`
- Upstream artifacts read by these scripts:
  `results/csvs/tier4_tau_nonlinearity.csv`,
  `results/csvs/tier4_sample_size.csv`,
  `results/csvs/tier4_signal_weight_z.csv`,
  `results/csvs/tier4_latent_scale.csv`, and
  `results/csvs/tier4_cate_form.csv`.

The current runner default is 100 replicates, while the shipped CSVs at the
fixed commit contain 20. These checks use the complete shipped range and fail
if any requested CALM-NN replicate is missing, duplicated, or marked failed.

## Upstream source map

The following fixed links establish the comparison contract:

- The [experiment worker](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/experiments/common.py#L129-L175)
  constructs the seed, calls `generate_data` once, passes the same RCT sample to
  every method, and scores every prediction against the returned `tau_true`.
- The [metric implementation](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/src/utils.py#L193-L205)
  defines RMSE as `sqrt(mean((tau_hat - tau_true)**2))`, which is the definition
  used in both reproduction scripts.
- The five sweep runners fix the base configuration, varied values, and output
  file: [frequency](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/experiments/run_tier4_tau_nonlinearity.py#L8-L48),
  [RCT sample size](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/experiments/run_tier4_sample_size.py#L8-L43),
  [shared-signal weight](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/experiments/run_tier4_signal_weight_z.py#L8-L43),
  [latent scale](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/experiments/run_tier4_latent_scale.py#L8-L43), and
  [CATE form](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/experiments/run_tier4_cate_form.py#L8-L43).
- The upstream [RACER implementation](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/src/methods/racer.py#L17-L57)
  uses `concat_uz`, the same five folds, arm-specific ridge with `alpha=0.5`,
  the doubly robust pseudo-outcome with `p1=0.5`, and a final LASSO. The parity
  script reproduces lines 17-45 and substitutes the MLP only for lines 46-55.
- The DGP assigns RCT treatment as an independent Bernoulli(0.5), coded
  `-1/+1`, in [lines 372-379](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/src/dgp.py#L372-L379).
- With linear measurement, the DGP selects analytic truth and constructs
  $\tau^r(U,Z)$ by conditioning the latent OS covariate on the observed RCT
  covariates in [lines 477-567](https://github.com/AsiaeeLab/calm-cate/blob/2d68dc6a914b6b9111872903c49fc7e413a5e888/src/dgp.py#L477-L567).

The local copies of the configuration and seed rule make the controls runnable
without importing the upstream experiment dispatcher. Commit and clean-tree
checks ensure that the imported DGP, utilities, private MLP helper, and shipped
CSVs are the fixed versions referenced above in Git's local object database.
This guards against working-tree drift; it is not independent authentication
of the remote repository's identity.

## Committed run

- Run date: 2026-08-30
- Platform: macOS 26.5.2, arm64
- Python: 3.13.9
- NumPy: 2.3.5
- pandas: 2.3.3
- SciPy: 1.16.3
- scikit-learn: 1.7.2
- PyTorch: 2.11.0
- Device: CPU
- Threads: common BLAS/OpenMP environment variables and PyTorch intra/inter-op threads set to 1
- Replicates: all 20 shipped seeds for each sweep cell

The package versions above describe the recorded run. The current
`requirements.txt` pins PyTorch 2.13.0 to address
[GHSA-rrmf-rvhw-rf47](https://github.com/advisories/GHSA-rrmf-rvhw-rf47).
A CPU rerun with Python 3.13.11 on Apple silicon reproduced all four reference
CSVs within an absolute tolerance of `1e-12`, with identical comparison
outcomes. The upstream repository states that its full codebase was developed
and tested with Python 3.10.

The scripts import the upstream DGP and utilities. The parity check also imports
the private helper `_fit_cate_mlp`; exact neural values can vary under a
different PyTorch build or device. The committed parity values are from the CPU
environment above. The scripts do not promise byte-identical neural output,
even on a similar platform.

## Reading and authenticating the outputs

The `results/*_per_replicate.csv` files are the primary numerical records. The
summary CSVs are deterministic aggregations produced by the same scripts.
Positive `constant_minus_calm` and `racer_minus_calm` values mean that the
respective comparison method has higher RMSE than the shipped CALM-NN value.

The reported 95% intervals are ordinary two-sided Student-t intervals for the
mean of 20 paired replicate gaps. They assume the simulation replicates are
independent draws, are not multiplicity-adjusted, and are descriptive
sensitivity summaries rather than confirmatory inference.

The checks were designed after inspecting the published paper, code, and
shipped CSVs. They are post-hoc benchmark diagnostics, not preregistered tests.
The DGP returns oracle `tau_true` for scoring, but neither fitted control
receives it as training input.

Run `python verify_results.py` to reconstruct the summaries, check the stated
numerical counts and table, and compare the public files with the bundled
`SHA256SUMS` consistency manifest. The manifest is not a digital signature or
an independently anchored authentication record.

The RCT constant is a sanity reference, not a competing heterogeneity
estimator. The parity check changes only RACER's final learner and therefore
must not be described as an equal-capacity comparison of the full pipelines.
