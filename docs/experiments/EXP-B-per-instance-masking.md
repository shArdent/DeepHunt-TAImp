# Experiment B — Per-Instance Masking and Decoupled Dropout

- **Status:** Implementation, unit verification, and five-run D1/D2 training completed.
- **Experiment branch:** `exp-b-per-instance-masking`
- **Baseline:** `deephunt-fixed` at `99a0feea3b13c5d42dcfd9cfd125beb4e20dee5c`
- **Training code commit:** `be789e656f070c10cfe86da29a2d76009a89371d`
- **Results directory:** `res_colab_exp_b/`
- **Metric table:** `res_colab_exp_b/metrics_exp_b.csv`
- **Chronological log:** `experiments/exp-b-per-instance-masking/history.md`

## 1. Motivation

The baseline `data_aug` masks whole node rows and whole feature columns with
probability `noise_rate`. For D1 (`noise_rate=0.3`), that masks about 51% of
all elements (`1 - 0.7 * 0.7`), and the same `noise_rate` also controls the
GAE internal dropout. Experiment B changes both:

1. input masking becomes independent per `(node, feature)` element;
2. input masking (`mask_rate`) and GAE dropout (`dropout`) are configured
   separately.

## 2. Isolation and configuration

Changed/added on the fork branch:

- `models/noise_engineering.py`: added `per_instance_feature_mask`,
  `masked_fraction`, and `apply_masking`; original `data_aug` is retained.
- `models/train.py`: added `resolve_training_config`, switched to selectable
  masking, decoupled dropout/mask, and logged the actual masked fraction.
- `config/D1_exp_b.yaml`, `config/D2_exp_b.yaml`: experiment configs.
- `verification/colab_run_exp_b.py`: device-aware 5-run runner.
- `verification/verify_exp_b.py`: five focused unit checks.

Unchanged on purpose:

- `config/D1.yaml` and `config/D2.yaml`.
- Encoder/decoder architecture, `GraphConv`, `norm`, `RankingLoss`, feedback
  SGD optimizer, eval/no-grad fixes, and the D2 39/94 split.
- `AdaptiveModalLoss` from Experiment A (not included). `loss_type` resolves
  to the original `modal` loss.

Experiment B config values:

| Dataset | `mask_mode` | `mask_rate` | `dropout` | legacy `noise_rate` |
|---|---:|---:|---:|---:|
| D1 | `per_instance` | 0.3 | 0.1 | 0.3 |
| D2 | `per_instance` | 0.3 | 0.1 | 0.5 |

Because `dropout` and masking changed together, Experiment B is a combined
intervention and cannot by itself attribute an effect to masking alone.

## 3. Unit verification

Command:

```text
python verification/verify_exp_b.py
```

Result: **all 5 checks PASS** in the local environment and the Colab T4
training environment.

- Per-instance masked fraction: D1 `0.3004`, D2 `0.3003`; zero rows/columns
  `0.0000`.
- Legacy masked fraction: D1 `0.5142`, D2 `0.5159`; legacy behavior matched
  `data_aug` bit-for-bit with the same RNG seeds.
- `mask_rate=0` returned the unchanged input object/tensor.
- Changing `mask_rate` did not change `nn.Dropout.p`, and changing `dropout`
  did not change masking.
- Baseline config hashes were unchanged; experiment configs resolved to
  `loss_type='modal'`.

Stdout: `experiments/exp-b-per-instance-masking/verification_stdout.txt`.

## 4. Full-run protocol

- Google Colab Tesla T4 15,360 MiB.
- Python 3.11.18, PyTorch 2.4.0+cu121, DGL 2.4.0+cu121, NumPy 1.26.4,
  pandas 2.2.3, scikit-learn 1.5.2, SciPy 1.13.1.
- D1 and D2, five runs each, seed `-1` (no seeding, baseline protocol).
- Whole training set; GAE max 1000 epochs; feedback 5 epochs (D1), 50 (D2).
- Fixed splits: D1 63 feedback / 147 test, D2 39 / 94.
- Run window: approximately 2027-01-01 07:34–07:52 UTC.
- Actual masked fraction: D1 mean `0.300007`, D2 mean `0.299988`.

## 5. Results

Mean ± sample standard deviation over five runs. Delta is Experiment B minus
the fixed baseline.

### D1

| Setting | Metric | Fixed baseline | Experiment B | Delta |
|---|---|---:|---:|---:|
| Naive | A@1 | 0.7714 ± 0.0037 | 0.6776 ± 0.0196 | -0.0938 |
| Naive | A@3 | 0.8871 ± 0.0061 | 0.8285 ± 0.0074 | -0.0586 |
| Naive | A@5 | 0.9510 ± 0.0057 | 0.8817 ± 0.0037 | -0.0693 |
| Naive | Avg@5 | 0.8778 ± 0.0062 | 0.8022 ± 0.0085 | -0.0756 |
| Feedback | A@1 | 0.7796 ± 0.0061 | 0.6939 ± 0.0144 | -0.0857 |
| Feedback | A@3 | 0.8953 ± 0.0037 | 0.8367 ± 0.0048 | -0.0586 |
| Feedback | A@5 | 0.9497 ± 0.0061 | 0.8926 ± 0.0057 | -0.0571 |
| Feedback | Avg@5 | 0.8863 ± 0.0044 | 0.8163 ± 0.0064 | -0.0700 |

### D2

| Setting | Metric | Fixed baseline | Experiment B | Delta |
|---|---|---:|---:|---:|
| Naive | A@1 | 0.4468 ± 0.0000 | 0.5298 ± 0.0205 | +0.0830 |
| Naive | A@3 | 0.7681 ± 0.0047 | 0.8106 ± 0.0139 | +0.0425 |
| Naive | A@5 | 0.9043 ± 0.0000 | 0.9128 ± 0.0089 | +0.0085 |
| Naive | Avg@5 | 0.7221 ± 0.0019 | 0.7706 ± 0.0101 | +0.0485 |
| Feedback | A@1 | 0.7915 ± 0.0059 | 0.7596 ± 0.0059 | -0.0319 |
| Feedback | A@3 | 0.9277 ± 0.0089 | 0.9128 ± 0.0047 | -0.0149 |
| Feedback | A@5 | 0.9468 ± 0.0000 | 0.9425 ± 0.0161 | -0.0043 |
| Feedback | Avg@5 | 0.9000 ± 0.0043 | 0.8851 ± 0.0086 | -0.0149 |

### Per-run results

| Dataset | Run | GAE epochs | Feedback epochs | Naive Avg@5 | Feedback Avg@5 |
|---|---:|---:|---:|---:|---:|
| D1 | 1 | 54 | 5 | 0.8136 | 0.8231 |
| D1 | 2 | 57 | 5 | 0.7959 | 0.8068 |
| D1 | 3 | 57 | 5 | 0.8054 | 0.8204 |
| D1 | 4 | 54 | 5 | 0.8041 | 0.8177 |
| D1 | 5 | 61 | 5 | 0.7918 | 0.8136 |
| D2 | 1 | 57 | 50 | 0.7787 | 0.8894 |
| D2 | 2 | 24 | 50 | 0.7532 | 0.8702 |
| D2 | 3 | 59 | 50 | 0.7723 | 0.8851 |
| D2 | 4 | 40 | 50 | 0.7766 | 0.8915 |
| D2 | 5 | 36 | 50 | 0.7723 | 0.8894 |

## 6. Findings

- **D1 shows a large drop** in both naive and feedback metrics
  (`-0.0756` and `-0.0700` Avg@5). This is consistent across all five runs,
  not driven by one outlier.
- **D2 naive improves substantially** (`+0.0485` Avg@5, largely from A@1),
  while **D2 feedback decreases** (`-0.0149` Avg@5).
- The run masked fraction matched the configured 0.3 in both datasets, so the
  masking-rate implementation reached its intended runtime target.
- D1 GAE ran far longer before early stopping (54–61 epochs) than the fixed
  baseline (typically 9–27 epochs), while still ending with worse evaluation
  metrics.
- The result does **not** support the hypothesis that removing the aggressive
  batch-level masking/dropout will recover D1. Because dropout and masking
  changed together, a follow-up 2x2 or one-factor ablation would be needed to
  isolate their effects.
- Descriptive result only: five runs with seed `-1`; no significance test is
  claimed.

## 7. Artifacts

- `res_colab_exp_b/metrics_exp_b.csv`: ten-run metric table.
- `res_colab_exp_b/{D1,D2}/run_1..5/`: `metrics.json`, `gae_history.csv`,
  `res.json` (plus checkpoints and per-case CSVs in Colab).
- `res_colab_exp_b/{D1,D2}/run_*.log`: complete run logs.
- `experiments/exp-b-per-instance-masking/verification_stdout.txt`.
- `experiments/exp-b-per-instance-masking/history.md`.
