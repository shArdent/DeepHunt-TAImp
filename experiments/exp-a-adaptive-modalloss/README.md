# Experiment A artifacts

This directory stores the ledger and raw artifacts for **Experiment A:
Adaptive ModalLoss (uncertainty weighting)**.

- Narrative and technical record: `../../docs/experiments/EXP-A-adaptive-modalloss.md`
- Chronological log: `history.md`
- One row per training run: `runs.csv`
- Raw verification output: `verification_stdout.txt`
- Verification environment: `verification_environment.txt`

## Status

- Implementation and unit verification: complete.
- Five-run D1/D2 training: complete (10/10 runs, no failures).
- Results and findings: `docs/experiments/EXP-A-adaptive-modalloss.md`.
- Per-run metrics: `runs.csv`; raw run artifacts: `runs/<run_id>/`.

## Run artifact layout

Each training run receives a new directory and never overwrites an older run:

```text
runs/<UTC timestamp>_<dataset>_run<index>/
├── metadata.json   # commit, branch, host/accelerator, timestamps, run ID
├── config.yaml     # effective configuration used by the run
├── weights.json    # model.modal_loss_weights and per-span mapping
├── metrics.json    # naive/feedback metrics and timing
├── stdout.log      # complete training/evaluation output
└── res.json        # evaluation payload, if produced by the runner
```

Checkpoints (`*.pkl`) may be kept outside Git; metadata, metrics, weights,
configs, and logs are the minimum tracked artifacts.

## Recording rules

1. Record the exact commit and working-tree status before launching a run.
2. Use a new run ID; retries are new rows and new directories.
3. Copy metrics from `metrics.json`; do not transcribe them manually.
4. Append to `history.md` and `runs.csv`; do not rewrite earlier entries.
5. Keep all outputs outside `res/`, `res_colab_fixed/`, and existing
   `verification/` artifacts from the fixed baseline.
