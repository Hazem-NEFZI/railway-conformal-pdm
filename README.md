# railcp: trustworthy uncertainty for railway predictive maintenance

[![Live dashboard](https://img.shields.io/badge/live%20dashboard-open-0b4f8a)](https://hazem-nefzi.github.io/railway-conformal-pdm/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2e7d32)](LICENSE)
[![Data: real](https://img.shields.io/badge/data-MetroPT--3%20%C2%B7%20MetroPT2%20%C2%B7%20C--MAPSS-6b7280)](DATA.md)

Conformal prediction for AI models on time series, with finite-sample guarantees, built and tested on **real
railway data** (the air production unit of Porto metro trains) and on the reference RUL benchmark (NASA C-MAPSS).

### ▶ [Open the live dashboard](https://hazem-nefzi.github.io/railway-conformal-pdm/)

It runs in the browser, with nothing to install. Every interval, alarm and coverage figure is recomputed on the page
from the trained models' outputs on real data. You can change the method, α and the engine, and score your own
compressor recording. For the full Streamlit app (live model inference, uploads, more methods), see
[Interactive app](#interactive-app).

[![The live dashboard](docs/images/dashboard_header.png)](https://hazem-nefzi.github.io/railway-conformal-pdm/)

**Read next:** [technical report](REPORT.md) · [theory and proofs](docs/theory.md) ·
[state of the art](docs/state_of_the_art.md) · [data provenance](DATA.md)

## Key results

All numbers come from [`REPORT.md`](REPORT.md), which the scripts in `experiments/` regenerate. Targets are 90 %
coverage for intervals and α = 1 % for alarms.

| Task (real or benchmark data) | Usual practice | Conformal, this repository |
|---|---|---|
| **RUL interval**, C-MAPSS FD001: share of a new engine's life covered, mean of 200 calibration re-splits | MC dropout **80.1 %**, deep ensemble **83.5 %**, quantile regression **81.3 %**; split CP on pooled windows **87.9 %** | unit-level CP **95.1 %**, unit-level normalized CP **94.5 %** |
| **RUL interval**, all four C-MAPSS fleets, same protocol | 76.9 % to 97.6 % depending on the fleet: too narrow on some, much too wide on others | unit-level CP, normalized CP and CQR: **92.0 % to 95.5 %** on every fleet |
| **Alarms**, MetroPT-3 metro compressor, Mahalanobis detector | threshold set on training scores: alarm rate **31.16 %** in normal operation | **4/4** reported air leaks alarmed within 24 h; alarm rate **1.69 %**, or **0.32 %** on windows without the leak signature |
| **Alarms**, MetroPT2, every setting frozen from MetroPT-3 | n/a | **2/2** failures alarmed; alarm rate **0.00 %** in normal operation |
| **Forecast** of oil temperature 30 min ahead, labels 3 steps late, MetroPT-3 | static split CP: **98.7 %** coverage, intervals **13.97 °C** wide | ACI: **90.0 %** overall, **87–94 %** in every week, **8.75 °C** wide |

The library ships 27 tests, including a finite-sample validity test for each guarantee. No public, real dataset of
railway point machines or track circuits could be obtained (see [`DATA.md`](DATA.md)). The methods are built for that
setting (fleets of assets, delayed labels, alarm budgets) and transfer unchanged.

## How it works

```mermaid
flowchart LR
    subgraph data["Real data"]
        A["NASA C-MAPSS<br/>4 turbofan fleets"]
        B["MetroPT-3 and MetroPT2<br/>metro air production unit"]
    end
    subgraph models["AI models"]
        C["CNN deep ensemble, MC dropout,<br/>quantile net: remaining life"]
        D["Mahalanobis, autoencoder,<br/>Isolation Forest: anomaly score"]
        E["LightGBM: oil temperature<br/>30 min ahead"]
    end
    subgraph conformal["Conformal layer: railcp"]
        F["Unit-level split CP<br/>RUL interval and guaranteed lower bound"]
        G["Conformal p-values, Vovk-Wang<br/>alarms with a stated false-alarm rate"]
        H["ACI, quantile tracker, NexCP<br/>intervals under drift, delayed labels"]
    end
    A --> C --> F
    B --> D --> G
    B --> E --> H
    F --> I["Streamlit app<br/>and web dashboard"]
    G --> I
    H --> I
```

| | |
|---|---|
| State of the art | [`docs/state_of_the_art.md`](docs/state_of_the_art.md): conformal prediction for time series and PdM, about 50 checked references |
| Theory | [`docs/theory.md`](docs/theory.md): unit-level (fleet) conformal calibration with proofs, ACI with delayed labels, conformal alarms |
| Library | `src/railcp`: split, normalized, CQR, Mondrian, **unit-level** CP; ACI, quantile tracking, NexCP, rolling CP; conformal p-values with Vovk–Wang combination, delayed-feedback recalibration and alarm censoring |
| Models | deep ensembles, MC dropout and quantile CNNs for RUL; Mahalanobis, autoencoder and Isolation Forest detectors; LightGBM forecaster |
| Experiments | `experiments/`: every number in the report is produced by these scripts |
| Report | [`REPORT.md`](REPORT.md): results, figures and limitations |
| Data | [`DATA.md`](DATA.md): provenance, licences, checksums, known issues |
| App | `app/`: Streamlit app for exploring results and testing your own data |
| Web dashboard | `web/`: static page that recomputes the conformal procedures in the browser, [live here](https://hazem-nefzi.github.io/railway-conformal-pdm/) |

## The dashboard

Each screenshot links to the matching section of the [live dashboard](https://hazem-nefzi.github.io/railway-conformal-pdm/).

<table>
<tr>
<td width="50%" valign="top"><a href="https://hazem-nefzi.github.io/railway-conformal-pdm/#rul"><img src="docs/images/dashboard_rul.png" alt="Remaining useful life with a conformal band and lower bound"></a><br><b>A lower bound on remaining life.</b> Pick a fleet, a test engine, a method and α. The band and its lower bound are recomputed from the calibration engines.</td>
<td width="50%" valign="top"><a href="https://hazem-nefzi.github.io/railway-conformal-pdm/#coverage"><img src="docs/images/dashboard_coverage.png" alt="Coverage of conformal and Gaussian intervals"></a><br><b>Coverage against the target.</b> Conformal and Gaussian bands on the official NASA test set, with reliability curves and the life given up by each lower bound.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://hazem-nefzi.github.io/railway-conformal-pdm/#alarms"><img src="docs/images/dashboard_alarms.png" alt="Conformal alarms on the metro air compressor"></a><br><b>Alarms with a stated false-alarm rate.</b> Choose the detector, calibration mode, α and number of windows combined on the real compressor stream. Alarms are drawn against the operator's failure reports.</td>
<td width="50%" valign="top"><a href="https://hazem-nefzi.github.io/railway-conformal-pdm/#forecast"><img src="docs/images/dashboard_forecast.png" alt="Online conformal forecast intervals"></a><br><b>Online intervals under drift.</b> ACI, quantile tracking, rolling and static split CP on oil temperature, week by week, with labels arriving 30 min late.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://hazem-nefzi.github.io/railway-conformal-pdm/#upload"><img src="docs/images/dashboard_upload.png" alt="Scoring an uploaded compressor recording"></a><br><b>Score your own recording.</b> Upload an APU recording in MetroPT format, or load the real excerpt of 16–19 April 2020, which contains the air leak reported on the 18th. Nothing leaves the browser: the file is scored on the page with the study's detector.</td>
<td width="50%" valign="middle" align="center"><h3><a href="https://hazem-nefzi.github.io/railway-conformal-pdm/">▶ Open the live dashboard</a></h3>Runs in any browser, nothing to install.<br>Also on the page: the guarantees, the data and the limits of the study.</td>
</tr>
</table>

## Result figures

<table>
<tr>
<td width="50%" valign="top"><img src="results/figures/cmapss_e3_coverage.png" alt="Engine-averaged coverage over 200 re-splits"><br><b>Coverage of 90 % RUL intervals on four fleets</b>, 200 calibration re-splits (dot: mean, bar: 5–95 %). Only engine-level conformal calibration reaches the red target line on every fleet.</td>
<td width="50%" valign="top"><img src="results/figures/cmapss_engine_example.png" alt="Conformal band against a Gaussian band on engine 49"><br><b>One engine, cycle by cycle.</b> FD001 engine 49 (303 cycles). The unit-level normalized band covers the capped RUL at every cycle. The Gaussian ensemble band is narrower (33 cycles against 49) and misses on 41 cycles.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="results/figures/forecast_weekly_coverage.png" alt="Weekly coverage of online conformal methods"><br><b>Weekly coverage of 90 % forecast intervals</b> on MetroPT-3 (left) and MetroPT2 (right). ACI and the quantile tracker stay near the target every week. Rolling split CP swings more (79–97 % on MetroPT-3), and a static calibration over-covers (93–100 %).</td>
<td width="50%" valign="top"><img src="results/figures/metropt3_alarms.png" alt="Conformal p-values and alarms on MetroPT-3"><br><b>Conformal alarms on MetroPT-3.</b> Combined p-values (1 h Vovk–Wang) with static and with delayed-label recalibration plus censoring. Red bands are the reported air leaks. The bottom panel is the compressor duty cycle.</td>
</tr>
</table>

## Interactive app

The Streamlit app runs the trained models live, so it needs Python (see [Quick start](#quick-start)):

```bash
streamlit run app/Home.py
```

<table>
<tr>
<td width="50%" valign="top"><img src="docs/images/app_rul_explorer.png" alt="RUL Explorer page"><br><b>RUL Explorer.</b> Live inference on any NASA test engine: conformal band, guaranteed lower bound and the maintenance decision it implies.</td>
<td width="50%" valign="top"><img src="docs/images/app_calibration_lab.png" alt="Calibration Lab page"><br><b>Calibration Lab.</b> MC dropout, deep ensembles, quantile regression and conformal methods side by side: coverage, width, conditional coverage, reliability, 200 re-splits.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/images/app_metro_monitor.png" alt="Metro Monitor page"><br><b>Metro Monitor.</b> Replay the real compressor stream: detector, calibration mode, α and aggregation. Alarms are drawn against the operator's failure reports.</td>
<td width="50%" valign="top"><img src="docs/images/app_forecast_lab.png" alt="Forecast Lab page"><br><b>Forecast Lab.</b> Online conformal intervals (ACI, quantile tracker, NexCP, rolling, static) with delayed labels.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/images/app_test_your_data.png" alt="Test Your Data page"><br><b>Test Your Data.</b> Upload an engine trajectory (C-MAPSS format) or an APU recording (MetroPT format), or use the real-data samples. Shown: the real excerpt of 16–19 April 2020, with the air leak reported on the 18th detected.</td>
<td width="50%" valign="top"><img src="docs/images/app_home.png" alt="App home page"><br><b>Home.</b> The three datasets and the headline results.</td>
</tr>
</table>

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e ".[app,dev]"
```

```bash
python experiments/download_data.py
```

```bash
pytest -q
```

`download_data.py` fetches MetroPT-3 (UCI), MetroPT2 (Zenodo) and C-MAPSS (NASA) and checks every file against the
SHA-256 sums of `DATA.md`. If the NASA archive is unreachable, put the 12 C-MAPSS text files in `data/raw/cmapss/`
by any route and rerun it: they are verified against `data/raw/cmapss/SHA256SUMS`.

To run the dashboard locally instead of using the live page:

```bash
python -m http.server 8000 -d web
```

Then open http://localhost:8000.

## Reproduce everything

Times are for a 4-core CPU without GPU.

| Step | Command | Time |
|---|---|---|
| Train the RUL models (4 subsets × 5 ensemble members + quantile net) and export predictions | `python experiments/cmapss_train.py` | ~1 h |
| Evaluate RUL uncertainty (3 protocols, 200 re-splits) | `python experiments/cmapss_evaluate.py` | ~1 min |
| Repeatability of MC dropout (5 seeds) | `python experiments/mc_dropout_repeatability.py` | ~1 min |
| Conformal anomaly detection on MetroPT-3, then MetroPT2 | `python experiments/metropt_anomaly.py --dataset metropt3` and `--dataset metropt2` | ~10 min |
| Online conformal forecasting | `python experiments/metropt_forecast.py --dataset metropt3` and `--dataset metropt2` | ~5 min |
| Sample files for the app | `python experiments/make_samples.py` | seconds |
| Figures and report tables | `python experiments/make_report.py` | ~1 min |
| Data for the web dashboard | `python experiments/export_web.py` | seconds |

Seeds are fixed everywhere (unit split 0, ensemble members 100–104, quantile net 200, variance heads 300–304).

## Layout

```
src/railcp/conformal/   quantiles, regression (split/normalized/CQR/Mondrian/unit-level), online, anomaly
src/railcp/models/      RUL networks, model bundles, anomaly detectors
src/railcp/data/        C-MAPSS and MetroPT loaders and features
src/railcp/rul_uq.py    the RUL uncertainty methods compared in the report
experiments/            training, evaluation, export scripts
app/                    Streamlit app
web/                    static dashboard (published to GitHub Pages)
docs/                   state of the art, theory, README images
tests/                  unit and validity tests of the conformal procedures
```

## Résumé (FR)

Ce dépôt traite de la quantification d'incertitude de modèles d'IA sur séries temporelles pour la maintenance
prédictive ferroviaire, par **prédiction conforme**. Il comprend un état de l'art, une analyse théorique (calibration
conforme au niveau de l'actif pour des flottes d'équipements, ACI avec retour retardé, alarmes à taux de fausses
alarmes contrôlé, avec preuves), une bibliothèque Python testée, des expériences sur **données réelles** (unité de
production d'air des rames du métro de Porto, MetroPT-3 et MetroPT2) et sur le banc d'essai de référence C-MAPSS de
la NASA, ainsi qu'une application interactive et un [tableau de bord web en ligne](https://hazem-nefzi.github.io/railway-conformal-pdm/).
Aucun jeu de données public réel d'aiguillages ou de circuits de voie n'a pu être obtenu (voir `DATA.md`). Les
méthodes sont conçues pour ce cadre (flottes d'actifs, étiquettes retardées, budget de fausses alarmes) et s'y
appliquent sans modification.

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Data: CC BY 4.0 (MetroPT-3, MetroPT2) and public domain (C-MAPSS); see
`DATA.md` for the citations. The C-MAPSS files are included in `data/raw/cmapss/`; the MetroPT files (1.5 GB) are not
and are fetched by `experiments/download_data.py`. Trained models, results and the web data are included, so the app
and the dashboard run without retraining.
