# Experiment A — chronological history

Append-only log. Add new entries at the bottom; do not rewrite earlier
entries. Times are local (UTC+07:00) unless stated otherwise.

| # | Waktu | Kejadian | Commit | Detail dan artefak |
|---:|---|---|---|---|
| 1 | 2027-01-01 | Baseline diverifikasi, branch dibuat | `99a0fee` | `origin/deephunt-fixed` berada di `99a0feea3b13c5d42dcfd9cfd125beb4e20dee5c`; clone bersih. Dibuat `deephunt-fixed` lalu `exp-a-adaptive-modalloss`. |
| 2 | 2027-01-01 13:30 | Implementasi kode selesai | belum di-commit | `AdaptiveModalLoss` ditambahkan; `train.py` memakai adaptive loss, memasukkan parameter loss ke Adam, mencatat raw loss, dan memakai raw loss untuk early stopping/scheduler. Config dan arsitektur tidak diubah. |
| 3 | 2027-01-01 13:35 | Verifikasi lokal | `6463d59` (working tree) | `python verification/verify_exp_a.py`: **all 5 checks PASS**. Stdout: `verification_stdout.txt`; environment: `verification_environment.txt`. |
| 4 | 2027-01-01 13:37:14 | Commit implementasi | `6463d597fa6b4f87a83d86a00cda8834d8ca7941` | `feat: add adaptive modal loss for GAE pretraining`. File: `models/layers.py`, `models/train.py`. |
| 5 | 2027-01-01 13:37:21 | Commit verifikasi | `9953a562a9aa3e872e302a803c6dd4508c6e0de0` | `test: verify adaptive modal loss behavior`. File: `verification/verify_exp_a.py` dan artefak stdout/environment. |
| 6 | 2027-01-01 | Dokumentasi eksperimen | `1cdef01abf1c2bb58cbf67a4167b5857872daae3` | `docs: record experiment A protocol and history`. Narrative `docs/experiments/EXP-A-adaptive-modalloss.md`; indeks artefak, CSV, dan log ini ditambahkan. |
| 7 | 2027-01-01 13:38:33 | Encoding stdout diperbaiki | `b7c7149f0f7a2bec0922b643f89ff9c88216e5fb` | `fix: store verification stdout as UTF-8 text`. Isi stdout sama; file diubah dari UTF-16 menjadi teks UTF-8 agar diff dapat dibaca. |
| 8 | — | Training lima run D1/D2 | — | **Belum dijalankan.** Menunggu persetujuan setelah review diff dan hasil verifikasi. Belum ada angka performa yang dicatat. |
| 9 | 2027-01-01 13:44:06 | Runner eksperimen dibuat | `60a46b8d6b957b8c5c3e3c06368053bdcb7654a4` | `feat: add device-aware runner for experiment A`. Menambahkan `run_exp_a.py` dan `run_all_exp_a.py`; smoke test CPU 1 epoch lulus. |
| 10 | 2027-01-01 (sebelum 13:51) | Smoke test GPU | `60a46b8` | D2, 8 sampel, 1 epoch GAE, 1 epoch feedback, device CUDA T4: lulus. Artefak smoke tidak dimasukkan ke hasil resmi. |
| 11 | 2027-01-01 13:51:16 | Sepuluh run dimulai | `60a46b8` | Orchestrator menjalankan D1 run 1–5 lalu D2 run 1–5, seed `-1`, Colab T4, torch 2.4.0+cu121, DGL 2.4.0+cu121. Status: `orchestration_20270101T065116Z.json`. |
| 12 | 2027-01-01 14:02:41 | Sepuluh run selesai | `60a46b8` | **10/10 completed**, tanpa kegagalan. Durasi 11 menit 25 detik. Artefak tiap run tersimpan di `runs/<run_id>/`. |
| 13 | 2027-01-01 14:05 | Hasil dicatat | `60a46b8` + commit dokumentasi | Metrik, bobot, per-epoch history, stdout, dan res.json ditarik ke repo. `runs.csv` berisi 10 baris; hasil dan interpretasi ditambahkan ke `docs/experiments/EXP-A-adaptive-modalloss.md`. |

## Aturan untuk entri training berikutnya

Setiap run harus menambah entri baru yang memuat:

- run ID, dataset, indeks run, dan seed;
- commit serta status working tree saat run dimulai;
- waktu mulai/selesai dan environment (GPU/CPU, versi paket);
- jalur artefak di `runs/<run_id>/`;
- status (`completed`/`failed`) dan alasan bila gagal;
- ringkasan metrik yang diambil dari `metrics.json`.

Kegagalan dan retry tidak dihapus. Retry mendapat run ID baru.
