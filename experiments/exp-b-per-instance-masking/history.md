# Experiment B — chronological history

Append-only log. Times are local (UTC+07:00) unless stated otherwise.

| # | Waktu | Kejadian | Commit | Detail dan artefak |
|---:|---|---|---|---|
| 1 | 2027-01-01 | Branch dibuat | `99a0fee` | Dari `deephunt-fixed` dibuat branch `exp-b-per-instance-masking`. Baseline config tidak diubah. |
| 2 | 2027-01-01 (sebelum 14:26) | Implementasi selesai | working tree | `per_instance_feature_mask`, resolver masking/dropout, config Exp B, runner, dan `verify_exp_b.py` ditambahkan. Verifikasi lokal 5/5 PASS. |
| 3 | 2027-01-01 14:26:47 | Commit implementasi | `13622dfbe8f99a8121e0f1d3690725618d2faacf` | `feat: add Experiment B per-instance masking`. |
| 4 | 2027-01-01 (sekitar 14:32) | Verifikasi Colab menemukan masalah portabilitas | `13622df` | Hash config gagal karena checkout Git di Linux memakai LF sedangkan pemeriksaan lokal menghitung CRLF. Tidak ada perubahan pada config. |
| 5 | 2027-01-01 14:32:46 | Perbaikan verifikasi portabel | `be789e656f070c10cfe86da29a2d76009a89371d` | `fix: make Experiment B config hash check portable`; hash dinormalisasi ke LF. Verifikasi Colab kemudian 5/5 PASS. |
| 6 | 2027-01-01 (sebelum full run) | Smoke test GPU | `be789e6` | D2, 8 sampel, 1 epoch GAE, 1 epoch feedback: lulus; masked fraction `0.3065`. Artefak smoke tidak dimasukkan ke hasil resmi. |
| 7 | 2027-01-01 14:34–14:52 | Full run 10 run | `be789e6` | D1 run 1–5 lalu D2 run 1–5, seed `-1`, Config Exp B, T4. Output ke `res_colab_exp_b/`. |
| 8 | 2027-01-01 14:52 | Hasil lengkap | `be789e6` | 10/10 run selesai. Rata-rata masked fraction D1 `0.3000`, D2 `0.3000`. Tidak ada kegagalan. |
| 9 | 2027-01-01 14:55 | Hasil dicatat | commit dokumentasi | `metrics_exp_b.csv`, log, metrics/gae history per run, laporan, dan history ditambahkan ke branch. |

## Ringkasan outcome

- D1 naive Avg@5: `0.8022` vs fixed `0.8778` (`-0.0756`).
- D1 feedback Avg@5: `0.8163` vs fixed `0.8863` (`-0.0700`).
- D2 naive Avg@5: `0.7706` vs fixed `0.7221` (`+0.0485`).
- D2 feedback Avg@5: `0.8851` vs fixed `0.9000` (`-0.0149`).
