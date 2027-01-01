# Diagnostic Test 1 — D1 GAE Epoch Cap Sweep

Branch: `diag-d1-epoch-cap` from `deephunt-fixed` (`99a0fee`).

Each `(epoch_cap, run_id)` ran in a fresh subprocess with the fixed baseline
model, `ModalLoss`, Adam, masking, and LR scheduler. Only GAE early stopping
was disabled so training ran for exactly `epoch_cap` epochs. Feedback training
and evaluation followed the fixed baseline unchanged. Protocol: D1, 3 runs per
cap, seed `-1` (no seeding), Colab T4.

## Sanity check

A separate one-run sanity check at `epoch_cap=3` succeeded:
Naive Avg@5 `0.8898`, Feedback Avg@5 `0.8953` (stored under
`sanity_epoch_3/`; not included in the summary).

## Summary (`summary_epoch_cap.csv`)

Mean ± sample standard deviation over three runs.

| Cap | GAE loss | Naive A@1 | Naive A@3 | Naive A@5 | Naive Avg@5 | Feedback A@1 | Feedback A@3 | Feedback A@5 | Feedback Avg@5 | Total (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.3539 ± 0.0030 | 0.7755 ± 0.0000 | 0.8980 ± 0.0000 | 0.9592 ± 0.0000 | 0.8903 ± 0.0008 | 0.7936 ± 0.0079 | 0.8980 ± 0.0000 | 0.9660 ± 0.0000 | 0.8962 ± 0.0016 | 40.34 ± 0.46 |
| 5 | 0.3555 ± 0.0015 | 0.7755 ± 0.0000 | 0.8980 ± 0.0000 | 0.9592 ± 0.0000 | 0.8898 ± 0.0014 | 0.7914 ± 0.0039 | 0.8980 ± 0.0000 | 0.9660 ± 0.0000 | 0.8953 ± 0.0000 | 43.62 ± 0.89 |
| 8 | 0.3535 ± 0.0045 | 0.7755 ± 0.0000 | 0.8980 ± 0.0000 | 0.9592 ± 0.0000 | 0.8903 ± 0.0008 | 0.7936 ± 0.0039 | 0.8980 ± 0.0000 | 0.9660 ± 0.0000 | 0.8957 ± 0.0008 | 49.03 ± 0.37 |
| 10 | 0.3522 ± 0.0055 | 0.7755 ± 0.0000 | 0.8980 ± 0.0000 | 0.9592 ± 0.0000 | 0.8885 ± 0.0014 | 0.7959 ± 0.0000 | 0.8980 ± 0.0000 | 0.9637 ± 0.0039 | 0.8957 ± 0.0016 | 52.57 ± 0.09 |
| 12 | 0.3459 ± 0.0023 | 0.7710 ± 0.0039 | 0.8912 ± 0.0068 | 0.9547 ± 0.0039 | 0.8803 ± 0.0072 | 0.7823 ± 0.0068 | 0.8935 ± 0.0039 | 0.9569 ± 0.0104 | 0.8880 ± 0.0055 | 55.60 ± 0.42 |
| 15 | 0.3463 ± 0.0051 | 0.7710 ± 0.0039 | 0.8935 ± 0.0079 | 0.9501 ± 0.0104 | 0.8816 ± 0.0089 | 0.7868 ± 0.0039 | 0.8957 ± 0.0039 | 0.9547 ± 0.0104 | 0.8894 ± 0.0048 | 60.78 ± 1.29 |

## Avg@5 comparison

| Reference | Naive Avg@5 | Feedback Avg@5 |
|---|---:|---:|
| Paper D1 | 0.8890 | 0.8980 |
| Fixed Baseline T4 (early-stopped) | 0.8778 | 0.8863 |
| epoch_cap=3 | 0.8903 ± 0.0008 | 0.8962 ± 0.0016 |
| epoch_cap=5 | 0.8898 ± 0.0014 | 0.8953 ± 0.0000 |
| epoch_cap=8 | 0.8903 ± 0.0008 | 0.8957 ± 0.0008 |
| epoch_cap=10 | 0.8885 ± 0.0014 | 0.8957 ± 0.0016 |
| epoch_cap=12 | 0.8803 ± 0.0072 | 0.8880 ± 0.0055 |
| epoch_cap=15 | 0.8816 ± 0.0089 | 0.8894 ± 0.0048 |

## Observation

- Caps 3–10 closely match the paper-level D1 Avg@5 (`0.8885–0.8903` naive,
  `0.8953–0.8962` feedback).
- At cap 12 and 15, metrics drop toward the early-stopped fixed baseline
  (`0.8803–0.8816` naive, `0.8880–0.8894` feedback).
- GAE training loss keeps decreasing from cap 3 (`0.3539`) to cap 12
  (`0.3459`) while localization metrics fall after cap 10. This is the
  over-reconstruction signature this diagnostic was designed to check.

Per-run outputs are under `runs/epoch_XX/run_Y/` with `metrics.json`,
`gae_history.csv`, and `res.json`; per-run console logs are
`runs/epoch_XX/run_Y.log`.
