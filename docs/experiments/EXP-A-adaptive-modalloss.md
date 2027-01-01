# Experiment A — Adaptive ModalLoss (Uncertainty Weighting)

- **Status:** Implemented and unit-verified; five-run training **not launched**.
- **Experiment branch:** `exp-a-adaptive-modalloss`
- **Baseline:** `deephunt-fixed` at `99a0feea3b13c5d42dcfd9cfd125beb4e20dee5c`
- **Artifact directory:** `experiments/exp-a-adaptive-modalloss/`
- **Chronological log:** `experiments/exp-a-adaptive-modalloss/history.md`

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

Implementation commit: `6463d597fa6b4f87a83d86a00cda8834d8ca7941`.
Verification commit: `9953a562a9aa3e872e302a803c6dd4508c6e0de0`.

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

Result: **all 5 checks PASS**.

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

## 6. Training protocol

Status: **not launched**, awaiting approval after review of the diff and unit
verification.

Planned comparison:

- D1 and D2, five runs per dataset, using the benchmark protocol.
- Report naive and feedback A@1, A@3, A@5, and Avg@5.
- Record final learned weights per run and their distribution across runs.
- Compare against the fixed-baseline results without modifying those results.

Exact command, seed, environment, start/end time, and artifacts will be
recorded per run in `history.md` and `runs.csv`.

## 7. Results

### Unit verification

All 5 checks passed; full stdout is in
`experiments/exp-a-adaptive-modalloss/verification_stdout.txt`. The run used
the local CPU verification environment recorded in
`verification_environment.txt`.

### Training and ablation

Not available yet. No performance result is claimed until the five-run
training has been executed and its raw artifacts stored under
`experiments/exp-a-adaptive-modalloss/runs/`.

## 8. Interpretation to check after training

- Whether learned weights reduce the dominance of the 256-wide D2 span.
- Whether D1 changes are concentrated in the small trace/log spans.
- Whether gains/losses are consistent across five runs rather than driven by a
  single seed.
- Any instability of `log_vars` at the clamp bounds.
