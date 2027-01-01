# Experiment A — Adaptive ModalLoss (Uncertainty Weighting)

- **Status:** Implementation, unit verification, and five-run D1/D2 training completed.
- **Experiment branch:** `exp-a-adaptive-modalloss`
- **Baseline:** `deephunt-fixed` at `99a0feea3b13c5d42dcfd9cfd125beb4e20dee5c`
- **Training code commit:** `60a46b8d6b957b8c5c3e3c06368053bdcb7654a4`
- **Artifact directory:** `experiments/exp-a-adaptive-modalloss/`
- **Chronological log:** `experiments/exp-a-adaptive-modalloss/history.md`
- **Per-run table:** `experiments/exp-a-adaptive-modalloss/runs.csv`

## 1. Motivation

The fixed baseline reconstructs every modality span with equal weight. The
span sizes are very different:

| Dataset | Span index | Feature slice | Width |
|---|---:|---|---:|
| D1 | 0 | `[0, 52]` | 53 |
| D1 | 1 | `[73, 129]` | 57 |
| D1 | 2 | `[53, 61]` | 9 |
| D1 | 3 | `[62, 72]` | 11 |
| D2 | 0 | `[0, 255]` | 256 |
| D2 | 1 | `[256, 257]` | 2 |
| D2 | 2 | `[258, 265]` | 8 |

This experiment learns one homoscedastic uncertainty parameter per span so
the GAE pretraining objective can adapt the relative contribution of each
modality instead of weighting all spans equally.

## 2. Isolation constraints

Changed:

- `models/layers.py`: added `AdaptiveModalLoss`; original `ModalLoss` retained.
- `models/train.py`: uses the adaptive criterion during GAE pretraining.
- `verification/verify_exp_a.py`: focused unit verification.
- `experiments/exp-a-adaptive-modalloss/run_exp_a.py`: device-aware runner.
- `experiments/exp-a-adaptive-modalloss/run_all_exp_a.py`: five-run orchestrator.
- `experiments/exp-a-adaptive-modalloss/` and this document: experiment ledger.

Unchanged on purpose:

- `GraphSAGEEncoder`, `GraphSAGEDecoder`, `GraphConv`, and `norm`.
- Augmentation/masking and `RankingLoss`.
- Feedback training and its SGD optimizer.
- Existing eval-mode fixes and the D2 39/94 split.
- `config/D1.yaml` and `config/D2.yaml`.
- Existing results under `res/`, `res_colab_fixed/`, and existing verification
  artifacts.

## 3. Method and implementation

For span `m`, let `l_m` be its MSE reconstruction loss, `log_vars` the
learnable parameter, and

```text
s_m = clamp(log_vars[m], -3.0, 3.0)
L_adaptive = sum_m (exp(-s_m) * l_m + s_m)
```

At initialization `log_vars[m] = 0`, so `exp(-s_m) = 1` and
`L_adaptive = sum_m l_m`, matching `ModalLoss`. Clamping bounds the effective
weight to approximately `[exp(-3), exp(3)]` and prevents the learned scale
from diverging.

Implementation details:

- `AdaptiveModalLoss.log_vars` is the only learnable tensor (`4` values on D1,
  `3` on D2).
- `AdaptiveModalLoss.get_weights()` returns clamped, detached weights as
  positive Python floats: `exp(-s_m)` for each span.
- The criterion is moved to the model's device and its parameters are added
  to the same Adam optimizer with the GAE learning rate.
- Backpropagation uses the adaptive objective.
- `ModalLoss` is evaluated under `torch.no_grad()` to produce the unweighted
  `raw_modal_loss` diagnostic.
- Early stopping and `ReduceLROnPlateau` use `raw_modal_loss`, keeping the
  baseline comparison and LR schedule based on a non-negative, scale-stable
  reconstruction metric. The original improvement comparison is preserved by
  `_is_loss_improvement`.
- Every epoch prints `adaptive_loss`, `raw_modal_loss`, and the current span
  weights.
- After training, final weights are exposed as `model.modal_loss_weights`.
  The `train()` return value remains the model, so callers such as `main.py`
  do not need an API change.

Commits:

- Implementation: `6463d597fa6b4f87a83d86a00cda8834d8ca7941`
- Verification: `9953a562a9aa3e872e302a803c6dd4508c6e0de0`
- Device-aware runner/orchestrator: `60a46b8d6b957b8c5c3e3c06368053bdcb7654a4`

## 4. Configuration compatibility

No new configuration key is required. Both D1 and D2 YAML files are byte-for-byte
unchanged from the fixed baseline. Adaptive weighting is selected by this
experiment branch rather than by a runtime flag; switching back to
`deephunt-fixed` restores the original `ModalLoss` behavior.

## 5. Verification

Command:

```text
python verification/verify_exp_a.py
```

Environment and complete output are stored in:

- `experiments/exp-a-adaptive-modalloss/verification_environment.txt`
- `experiments/exp-a-adaptive-modalloss/verification_stdout.txt`

Result: **all 5 checks PASS** in both the local CPU environment and the Colab
training environment.

| Check | D1 | D2 |
|---|---|---|
| Initialization matches `ModalLoss` | max abs diff `0.000e+00` | max abs diff `0.000e+00` |
| Exact learnable parameter count | 4 | 3 |
| One Adam step changes `log_vars` | max delta `1.000e-03`, values `[0.001, 0.001, 0.001, 0.001]` | max delta `1.000e-03`, values `[0.001, 0.001, 0.001]` |
| `get_weights()` after clamped test values | `[20.085537, 1.648721, 0.606531, 0.049787]` | `[20.085537, 1.0, 0.049787]` |

Early-stopping check used a synthetic low-MSE batch and `log_vars = -3`:
`adaptive_loss = -8.999943`, `raw_modal_loss = 2.839479e-06`, and the raw
loss was still classified as an improvement. All weights were positive,
finite Python floats.

## 6. Training protocol executed

- Status: **completed**, no failed runs.
- Date: 2027-01-01, 06:51:16–07:02:41 UTC (13:51–14:02 UTC+07:00).
- Dataset/runs: D1 five runs, D2 five runs.
- Seed: `-1` (no seeding), matching the fixed-baseline benchmark protocol.
- GAE config: 1000 epochs maximum, early stopping on raw reconstruction loss.
- Feedback config: 5 epochs (D1), 50 epochs (D2).
- Device: Tesla T4 15,360 MiB on Google Colab.
- Environment: Python 3.11.18, PyTorch 2.4.0+cu121, DGL 2.4.0+cu121,
  NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, SciPy 1.13.1.
- Runner source commit: `60a46b8d6b957b8c5c3e3c06368053bdcb7654a4`.
- GPU smoke test preceded the ten recorded runs; it is not included in the
  results.

Orchestration command (in the repository root):

```text
python -u experiments/exp-a-adaptive-modalloss/run_all_exp_a.py \
  --source-commit 60a46b8d6b957b8c5c3e3c06368053bdcb7654a4
```

Each run directory contains `metadata.json`, `config.yaml`, `metrics.json`,
`weights.json`, `training_history.csv`, `stdout.log`, and `res.json`.
Orchestration status is in `orchestration_20270101T065116Z.json`.
Model checkpoints and per-case CSVs were kept in Colab and are not copied into
Git.

## 7. Results

### 7.1 Unit verification

All 5 checks passed; full stdout is in
`experiments/exp-a-adaptive-modalloss/verification_stdout.txt`. The local run
used the environment recorded in `verification_environment.txt`, and the same
checks passed under the Colab training environment.

### 7.2 Aggregate five-run results

Values are mean ± sample standard deviation. Δ is Experiment A minus the
fixed baseline; positive Δ is better.

#### D1

| Setting | Metric | Fixed baseline | Experiment A | Δ |
|---|---|---:|---:|---:|
| Naive | A@1 | 0.7714 ± 0.0037 | 0.7660 ± 0.0037 | -0.0054 |
| Naive | A@3 | 0.8871 ± 0.0061 | 0.8817 ± 0.0092 | -0.0054 |
| Naive | A@5 | 0.9510 ± 0.0057 | 0.9429 ± 0.0091 | -0.0081 |
| Naive | Avg@5 | 0.8778 ± 0.0062 | 0.8713 ± 0.0079 | -0.0065 |
| Feedback | A@1 | 0.7796 ± 0.0061 | 0.7741 ± 0.0057 | -0.0055 |
| Feedback | A@3 | 0.8953 ± 0.0037 | 0.8953 ± 0.0037 | 0.0000 |
| Feedback | A@5 | 0.9497 ± 0.0061 | 0.9565 ± 0.0078 | +0.0068 |
| Feedback | Avg@5 | 0.8863 ± 0.0044 | 0.8816 ± 0.0066 | -0.0047 |

#### D2

| Setting | Metric | Fixed baseline | Experiment A | Δ |
|---|---|---:|---:|---:|
| Naive | A@1 | 0.4468 ± 0.0000 | 0.4447 ± 0.0047 | -0.0021 |
| Naive | A@3 | 0.7681 ± 0.0047 | 0.7660 ± 0.0000 | -0.0021 |
| Naive | A@5 | 0.9043 ± 0.0000 | 0.9043 ± 0.0000 | 0.0000 |
| Naive | Avg@5 | 0.7221 ± 0.0019 | 0.7221 ± 0.0012 | 0.0000 |
| Feedback | A@1 | 0.7915 ± 0.0059 | 0.7979 ± 0.0000 | +0.0064 |
| Feedback | A@3 | 0.9277 ± 0.0089 | 0.9362 ± 0.0000 | +0.0085 |
| Feedback | A@5 | 0.9468 ± 0.0000 | 0.9468 ± 0.0000 | 0.0000 |
| Feedback | Avg@5 | 0.9000 ± 0.0043 | 0.9043 ± 0.0000 | +0.0043 |

### 7.3 Per-run results

| Dataset | Run | GAE epochs | Feedback epochs | Naive Avg@5 | Feedback Avg@5 |
|---|---:|---:|---:|---:|---:|
| D1 | 1 | 23 | 5 | 0.8639 | 0.8789 |
| D1 | 2 | 17 | 5 | 0.8776 | 0.8857 |
| D1 | 3 | 9 | 5 | 0.8816 | 0.8912 |
| D1 | 4 | 32 | 5 | 0.8653 | 0.8762 |
| D1 | 5 | 22 | 5 | 0.8680 | 0.8762 |
| D2 | 1 | 14 | 50 | 0.7234 | 0.9043 |
| D2 | 2 | 7 | 50 | 0.7213 | 0.9043 |
| D2 | 3 | 7 | 50 | 0.7213 | 0.9043 |
| D2 | 4 | 11 | 50 | 0.7213 | 0.9043 |
| D2 | 5 | 14 | 50 | 0.7234 | 0.9043 |

Full metrics, timings, weights, and artifacts are in `runs.csv` and each
run directory.

### 7.4 Learned span weights

Weight is `exp(-s_m)`; larger means the span contributes more strongly to the
optimized objective. Relative share is the weight divided by the sum of spans
for that run, averaged over five runs.

#### D1

| Span | Slice | Width | Weight (mean ± sd) | Relative share | Note |
|---:|---|---:|---:|---:|---|
| 0 | `[0, 52]` | 53 | 6.5407 ± 1.4040 | 16.38% | |
| 1 | `[73, 129]` | 57 | 15.8387 ± 6.8053 | 35.15% | max weight `20.0855` in 3/5 runs |
| 2 | `[53, 61]` | 9 | 10.3589 ± 3.6456 | 24.00% | |
| 3 | `[62, 72]` | 11 | 10.5456 ± 3.6775 | 24.46% | |

#### D2

| Span | Slice | Width | Weight (mean ± sd) | Relative share | Note |
|---:|---|---:|---:|---:|---|
| 0 | `[0, 255]` | 256 | 2.8640 ± 0.8983 | 34.18% | |
| 1 | `[256, 257]` | 2 | 2.5854 ± 0.6896 | 31.24% | |
| 2 | `[258, 265]` | 8 | 2.9033 ± 0.9344 | 34.58% | |

`20.0855 = exp(3)` is the maximum effective weight at the clamp boundary
`s_m = -3`.

### 7.5 Findings

- **D1:** aggregate performance is slightly lower than the fixed baseline:
  naive Avg@5 `-0.0065`, feedback Avg@5 `-0.0047`. Feedback A@5 is higher by
  `+0.0068`, but A@1 is lower and the aggregate Avg@5 is lower.
- **D2:** naive Avg@5 is unchanged; feedback Avg@5 is higher by `+0.0043`,
  with A@1 `+0.0064` and A@3 `+0.0085`. All five D2 feedback runs produced
  the same rounded metrics.
- **Weight behavior:** every learned weight is above 1, so the optimizer
  increased all span contributions rather than selectively suppressing the
  256-wide D2 span. D2 relative shares are close to equal (`34.18%`,
  `31.24%`, `34.58%`).
- **D1 weighting:** span 1 (`[73, 129]`) received the largest share
  (`35.15%`), while the three small spans received more relative share than
  span 0. Span 1 reached the maximum clamp weight in 3 of 5 runs, indicating
  boundary saturation.
- **Caveat:** five runs with seed `-1` follow the baseline protocol; the
  aggregate differences are descriptive and no significance test is claimed.

## 8. Artifacts and traceability

- `runs.csv`: one row per training run, with metrics and final weights.
- `runs/<run_id>/metadata.json`: commit, code hashes, environment, timestamps.
- `runs/<run_id>/metrics.json`: full metric payload and per-span weights.
- `runs/<run_id>/weights.json`: final weights and span mapping.
- `runs/<run_id>/training_history.csv`: per-epoch adaptive loss, raw loss,
  log-variance, and weights.
- `runs/<run_id>/stdout.log`: complete runner output for that run.
- `orchestration_20270101T065116Z.json`: ten-run status and summary.
- `history.md`: chronological record of implementation, verification, and run
  execution.
