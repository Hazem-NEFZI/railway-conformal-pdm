# railcp: trustworthy uncertainty for railway predictive maintenance

Conformal prediction for AI models on time series, with finite-sample guarantees, built and tested on **real
railway data** (the air production unit of Porto metro trains) and on the reference RUL benchmark (NASA C-MAPSS).

The project covers the full chain of a research internship on uncertainty quantification for predictive maintenance:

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
| Web dashboard | `web/`: static page that recomputes the conformal procedures in the browser |

## Results at a glance

See [`REPORT.md`](REPORT.md) for the full tables, the exact protocols and the caveats.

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

## Interactive app

```bash
streamlit run app/Home.py
```

| Page | What it does |
|---|---|
| RUL Explorer | live inference on any NASA test engine: conformal band, guaranteed lower bound, maintenance decision |
| Calibration Lab | compare MC dropout, deep ensembles, quantile regression and conformal methods: coverage, width, conditional coverage, reliability, 200 re-splits |
| Metro Monitor | replay the real compressor stream: detector, calibration mode, α and aggregation; alarms against the operator's failure reports |
| Forecast Lab | online conformal intervals (ACI, quantile tracker, NexCP, rolling, static) with delayed labels |
| Test Your Data | upload an engine trajectory (C-MAPSS format) or an APU recording (MetroPT format), or use the real-data samples |

## Web dashboard

```bash
python -m http.server 8000 -d web
```

Then open http://localhost:8000. The page loads the exported model outputs and recomputes every conformal interval,
alarm and coverage figure in the browser. It can also score your own APU recording with the study's Mahalanobis
detector, locally.

## Layout

```
src/railcp/conformal/   quantiles, regression (split/normalized/CQR/Mondrian/unit-level), online, anomaly
src/railcp/models/      RUL networks, model bundles, anomaly detectors
src/railcp/data/        C-MAPSS and MetroPT loaders and features
src/railcp/rul_uq.py    the RUL uncertainty methods compared in the report
experiments/            training, evaluation, export scripts
app/                    Streamlit app
web/                    static dashboard
docs/                   state of the art, theory
tests/                  unit and validity tests of the conformal procedures
```

## Résumé (FR)

Ce dépôt traite de la quantification d'incertitude de modèles d'IA sur séries temporelles pour la maintenance
prédictive ferroviaire, par **prédiction conforme**. Il comprend un état de l'art, une analyse théorique (calibration
conforme au niveau de l'actif pour des flottes d'équipements, ACI avec retour retardé, alarmes à taux de fausses
alarmes contrôlé, avec preuves), une bibliothèque Python testée, des expériences sur **données réelles** (unité de
production d'air des rames du métro de Porto, MetroPT-3 et MetroPT2) et sur le banc d'essai de référence C-MAPSS de
la NASA, ainsi qu'une application interactive et un tableau de bord web. Aucun jeu de données public réel
d'aiguillages ou de circuits de voie n'a pu être obtenu (voir `DATA.md`). Les méthodes sont conçues pour ce cadre
(flottes d'actifs, étiquettes retardées, budget de fausses alarmes) et s'y appliquent sans modification.

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Data: CC BY 4.0 (MetroPT-3, MetroPT2) and public domain (C-MAPSS); see
`DATA.md` for the citations. The C-MAPSS files are included in `data/raw/cmapss/`; the MetroPT files (1.5 GB) are not
and are fetched by `experiments/download_data.py`. Trained models, results and the web data are included, so the app
and the dashboard run without retraining.
