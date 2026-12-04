# Data: provenance, licences, integrity

Every number in this project comes from the three public datasets below. The raw files are not modified; all
preprocessing is code in `src/railcp/data/`. Checksums are SHA-256.

## 1. MetroPT-3: air production unit of a Porto metro train (real data)

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset id 791, DOI [10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R) |
| Licence | CC BY 4.0 |
| Reference | Davari, Veloso, Ribeiro, Pereira & Gama (2021), *Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry*, IEEE DSAA |
| File | `data/raw/metropt3/MetroPT3(AirCompressor).csv`, 218,300,507 bytes, SHA-256 `db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24` |
| Content | 1,516,948 rows, 2020-02-01 → 2020-09-01, one row every 10 s (with gaps when the train is out of service), 15 signals: 7 analogue (`TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current`) and 8 digital (`COMP, DV_eletric, Towers, MPG, LPS, Pressure_switch, Oil_level, Caudal_impulses`). Row count and signal list match the UCI listing. |
| Also stored | `uci_page.html` (the UCI page as downloaded) and `Data Description_Metro.pdf` (the official signal description) |

**Failure reports.** The UCI page says the data are unlabeled but publishes the operator's failure reports. They are
copied verbatim into `railcp.data.metropt.METROPT3_FAILURES`:

| # | Start | End | Failure | Severity |
|---|---|---|---|---|
| 1 | 2020-04-18 00:00 | 2020-04-18 23:59 | Air leak | High stress |
| 2 | 2020-05-29 23:30 | 2020-05-30 06:00 | Air leak | High stress |
| 3 | 2020-06-05 10:00 | 2020-06-07 14:30 | Air leak | High stress |
| 4 | 2020-07-15 14:30 | 2020-07-15 19:00 | Air leak | High stress |

The UCI table has two typos, recorded here for transparency: the id "#1" is used twice, and the report of the
May 29 leak reads "Maintenance on 30Apr" although the event is in May. Neither affects the timestamps used.

**Physics checked on the data** (used to design features, see `window_features`):
* `COMP == 0` means the compressor is **loading**: motor current ≈ 5.6 A, `TP2` and `DV_pressure` high, `H1` low.
* An air leak forces the compressor to run almost continuously: the loading fraction ("duty") goes to 1, and
  `DV_pressure` and oil temperature rise, while `TP3` and `MPG` drop. 98.8 % of the 10-minute windows inside the reported
  failures have duty > 0.9, against about 3 % of the windows of normal operation.

**The failure log is incomplete.** Several days outside the reports show the same signature for most of the day:
2020-05-20 (96.7 % of windows with duty > 0.9), 2020-06-23 (100 %) and 2020-06-24 (100 %). Most "false" alarms in
"normal" periods fall on windows with this signature: 82 % (Mahalanobis), 79 % (autoencoder) and 100 % (Isolation Forest)
of the alarm windows of static conformal detection (α = 0.01, 1 h aggregation), against 3.2–3.4 % of the non-alarm
windows (`failure_signature_check` in `results/metropt3/anomaly_evaluation.json`). The report therefore states
false-alarm rates against the official log *and* shows this caveat.

## 2. MetroPT2: same APU type, 2022 campaign (real data)

| | |
|---|---|
| Source | Zenodo record 7766691, DOI [10.5281/zenodo.7766691](https://doi.org/10.5281/zenodo.7766691) |
| Licence | CC BY 4.0 |
| Reference | Veloso, Ribeiro, Pereira & Gama (2022), *The MetroPT dataset for predictive maintenance*, Scientific Data 9, 764 |
| File | `data/raw/metropt2/MetroPT2.csv`, 1,209,663,443 bytes, SHA-256 `b62a95876d0d3f8d9250e62e218641125c56b01238bda42c6157fade319133f4` |
| Content | 7,116,940 rows, April → July 2022, 1 Hz, the same 15 APU signals (plus flowmeter and GPS columns, not used) |

Failure reports (from the Zenodo description, `METROPT2_FAILURES`): **air leak** 2022-06-04 10:19:24 → 14:22:39 and
**oil leak** 2022-07-11 10:10:18 → 2022-07-14 10:22:08.

MetroPT2 is used as an **external validation set**: every MetroPT design choice (features, detectors, α, aggregation,
recalibration settings) was frozen on MetroPT-3 before MetroPT2 was scored.

## 3. NASA C-MAPSS turbofan run-to-failure (simulated benchmark)

| | |
|---|---|
| Source | NASA Prognostics Center of Excellence data repository ("Turbofan Engine Degradation Simulation") |
| Licence | US Government work, public domain |
| Reference | Saxena, Goebel, Simon & Eklund (2008), *Damage propagation modeling for aircraft engine run-to-failure simulation*, PHM08 |
| Files | `data/raw/cmapss/{train,test,RUL}_FD00{1..4}.txt` + `readme.txt`; checksums in `data/raw/cmapss/SHA256SUMS` |

**How the files were obtained.** NASA's download bucket (`phm-datasets.s3.amazonaws.com`) answered *AccessDenied* from
this environment. The 12 files were therefore taken from public GitHub copies and verified three ways: the bytes in
`Rinovative/cmapss-rul-prediction` and in `robertofernandezmartinez/cmapss-rul-prediction` are identical, and both
match the SHA-256 recorded in the Git-LFS pointers of a third, independent copy (`ramymohamed-sudo/ml-docker`).
12/12 files passed. The engine counts match the NASA description:

| Subset | Train engines | Test engines | Conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | HPC |
| FD002 | 260 | 259 | 6 | HPC |
| FD003 | 100 | 100 | 1 | HPC + fan |
| FD004 | 249 | 248 | 6 | HPC + fan |

The bundled `readme.txt` swaps the FD004 counts (it says 248 train and 249 test); the files and the number of
lines of `RUL_FD004.txt` (248) give 249 and 248.

C-MAPSS is simulated, not railway data. It is used because it is the reference benchmark of the RUL-uncertainty
literature, so the conformal layer can be compared with published baselines, and because it is the only public
fleet of run-to-failure trajectories with official held-out ground truth.

## 4. What could not be found: railway point machines and track circuits

The internship targets point machines and track circuits. No public, real, labeled dataset for either could be
obtained:

* **Point machines.** The only open dataset in the literature, Cu-3300 (3,300 in-field current curves; Li, Yin, Tang
  & Gao, 2019, *Applied Sciences* 9(23), 5139), is no longer available from the authors' GitHub account. A public
  repository with point-machine current files was found but states neither the origin nor a licence of its data, so it
  was not used.
* **Track circuits.** Published work uses laboratory rigs or operator data under NDA (e.g. Chen, Roberts & Weston,
  2008); no open dataset was found.

The methods are deliberately written for this setting: a fleet of assets (unit-level calibration), streams with
delayed labels (online CP), and alarm thresholds with a known false-alarm rate (conformal p-values). They apply
unchanged to point-machine current curves or track-circuit voltage streams once such data are available.

## 5. Derived files

| Path | Produced by | Content |
|---|---|---|
| `data/raw/metropt3/metropt3.parquet`, `data/raw/metropt2/metropt2.parquet` | `railcp.data.metropt` | lossless (MetroPT-3) / float32 (MetroPT2) caches of the CSVs |
| `data/samples/*` | `experiments/make_samples.py` | short excerpts of the raw files in their original format, for the app's upload page |
| `results/**` | `experiments/*.py` | model outputs and evaluation JSON |
| `models/**` | `experiments/*.py` | trained models |
