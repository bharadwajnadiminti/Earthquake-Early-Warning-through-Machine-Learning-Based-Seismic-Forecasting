# Project Review Deck: slide content

**An Automatic Earthquake Forecasting System Using Machine Learning Approach**

Every number below comes from this repository and names the file it came from. Anything that isn't in the repo is marked `[MISSING: …]`, and anything that still needs checking is marked `[VERIFY]`. Regenerate all charts with `py -3.14 presentation/scripts/make_charts.py` and `make_diagrams.py`; `extract_facts.py` writes every quoted value to `assets/facts.json`.

---

## Brief for Claude Design (how to build the deck from this file)

- **Format:** 16:9, 23 slides, one clean light theme, and one sans-serif font family throughout (the charts use DejaVu Sans; Inter or Source Sans 3 pair well with it).
- **Palette:** use the same palette as the charts.
  - Ink `#0b0b0b`, secondary text `#52514e`, background `#fcfcfb`, hairlines `#e4e2dd`.
  - Accents: blue `#2a78d6` (neural nets / primary), orange `#eb6834` (boosted trees / highlight), aqua `#1baf7a` (AdaBoost), grey `#9a9893` (baselines).
  - Keep each colour's meaning the same on every slide.
- **Slide layout:** the "On-slide text" is the only text that goes on the slide. Place the named image from `assets/` as the main visual and render the "Data / table" block as a table where one is given. The "Speaker notes" go in the notes pane. The "Likely examiner questions" are for preparation only and are **not** shown on slides.
- **Images:** all PNGs are 300 dpi. Diagrams also have Mermaid sources in `assets/diagrams/` in case you prefer to redraw them natively.
- **Placeholders:** keep every `[MISSING: …]` visible, so the presenter can fill it in.

---

## Slide 1: Title

**Rubric:** Presentation & Clarity

**On-slide text**
- An Automatic Earthquake Forecasting System Using Machine Learning Approach
- Bharadwaj Nadiminti · 24EMDT7067 · MSc in Data Science
- Guide: `[MISSING: guide name]`
- `[MISSING: department, college]` · `[MISSING: review type, e.g. mid-term review]` · `[MISSING: date]`

**Visual:** (b) No chart. The designer may add a subtle background crop of `assets/fig_active_cells_map.png` (the world map of modelled cells).

**Data / table:** Title, name, roll number and programme come from `docs/project_proposal.pptx`, slide 1.

**Speaker notes:** Good morning. My project is an automatic earthquake forecasting system using machine learning. In one sentence: for every one-degree area of the Earth that has enough seismic history, my system gives the probability of a magnitude 4.5 or larger earthquake in the next one to seven days. I built it on the public USGS earthquake catalogue. I'll cover the problem, what the literature says, the gaps I address, my method and data, results with confidence intervals, and what is still pending. All the numbers I show come from my code's saved outputs.

**Likely examiner questions**
- *Is this prediction or forecasting?* Forecasting: it gives probabilities, not exact time, place and magnitude.
- *Why magnitude 4.5?* It's the usual "felt widely, can cause damage" threshold, and there are enough such events to learn from.

---

## Slide 2: Outline

**Rubric:** Presentation & Clarity

**On-slide text**
- Problem, literature and research gaps
- Objectives and methodology: data, features, models, evaluation
- Data collection, description and project timeline
- Results: accuracy, calibration, confidence intervals, backtest
- Discussion, progress vs objectives, conclusions, future scope

**Visual:** (b) None needed (a text slide). Optionally a horizontal 5-step bar in the accent colours.

**Data / table:** None.

**Speaker notes:** This is the flow of the talk. I'll start with why earthquake forecasting matters and what existing studies have done. Then I'll show the specific gaps I found and how each one maps to an objective. After that I'll explain the method: how I collected and prepared the data, which features and models I used, and, importantly, how I evaluated them fairly. Then come the results, including whether my best model is really better than a standard seismology baseline. I'll finish with progress against my objectives and the next steps.

**Likely examiner questions**
- *What is new compared with earlier work?* Leak-free evaluation against seismology baselines with confidence intervals, calibrated multi-day probabilities, and deep learning compared on the same test.

---

## Slide 3: Introduction and problem statement

**Rubric:** Literature Review & Theoretical Background

**On-slide text**
- Earthquakes strike suddenly; damage depends on warning and preparedness
- Exact prediction of time, place and magnitude is not possible today
- Probabilistic forecasting is the accepted, operational alternative
- Problem: no automated, calibrated multi-day risk map from public data
- Goal: P(M ≥ 4.5 within 1-7 days) for each 1° cell

**Visual:** (a) `assets/fig_magnitude_distribution.png`. A matplotlib chart from `outputs/02_processed/02_cleaned_catalog.csv` showing how rare large events are.

**Data / table**
| Value | Source |
|---|---|
| 246,453 cleaned events, 14,634 with M ≥ 4.5 | `outputs/02_processed/02_cleaning_report.json`; count of `mag ≥ 4.5` in `outputs/02_processed/02_cleaned_catalog.csv` |
| Proposal problem statement: "no reliable automated way to warn when and where a damaging earthquake will strike" | `docs/project_proposal.pptx`, slide 2 |

**Speaker notes:** Earthquakes cause sudden, large losses, and seismologists agree we cannot predict the exact time, place and size of the next big one. What is possible, and what agencies use, is probabilistic forecasting: saying how much more likely a large event is in a given area over the next days. This chart shows why that's hard. Big earthquakes are rare. Out of about 246,000 recorded events, only about 14,600 reach magnitude 4.5. My problem statement: build an automated system that turns the public catalogue into calibrated probabilities of a magnitude 4.5-plus event in each one-degree cell over the next one to seven days.

**Likely examiner questions**
- *Why can't you predict exact magnitude?* There is no reliable precursor. I give a Gutenberg-Richter magnitude range conditional on an event happening.
- *What does the bump just below M4.5 mean?* Global networks only record events above about M4 in many regions, so it's a completeness effect, not physics.

---

## Slide 4: Literature survey (1/2): machine learning for earthquake prediction

**Rubric:** Literature Review & Theoretical Background

**On-slide text**
- ML studies report high accuracy but often lack strong baselines
- Simple models frequently match deep networks on catalog data
- Comparisons hard: different datasets, targets and metrics
- (Table below: 6 studies, 2018-2020)

**Visual:** (b) A table (below), styled as a slide table.

**Data / table** (all verified on Crossref / Semantic Scholar; details from each paper's abstract)
| Author & Year | Method | Dataset | Key finding | Limitation |
|---|---|---|---|---|
| DeVries et al., 2018 (Nature) | Deep neural network on static stress features | Aftershocks of large earthquakes `[VERIFY: dataset size]` | ROC-AUC 0.85 vs 0.58 for Coulomb stress (as reported in Mignan & Broccardo, 2019) | Matched by a 2-parameter logistic regression (next row) |
| Mignan & Broccardo, 2019 (Nature) | Logistic regression (one neuron) | Same aftershock data as DeVries et al. | AUC 0.85 with 2 parameters vs 13,451; distance and slip give 0.86 | Spatial aftershock pattern only, no time forecast |
| Mallouhy et al., 2019 (IEEE ICT-DM) | 8 classifiers incl. RF, MLP, AdaBoost, SVM | A real earthquake catalog `[VERIFY: region and years]` | 3 of 8 models classified major events reliably | Event-level classification; no multi-day spatial forecast |
| Mignan & Broccardo, 2020 (Seismol. Res. Lett.) | Meta-analysis of 77 ANN studies (1994-2019) | Published literature | Simpler laws (exponential, power law) match ANN skill | Recommends transparent baselines; no new forecaster |
| Al Banna et al., 2020 (IEEE Access) | Systematic review, 84 AI studies | Published literature | Rule-based, shallow ML and DL compared by data and metrics | Studies use different data and metrics; hard to compare |
| Azis et al., 2020 (IEEE ICACSIS) | EDA + ML time-series models | Global catalog 1965-2016 | Forecasts yearly earthquake counts | Annual global counts; no location or short-term risk |

**Speaker notes:** My literature survey has two parts. This slide covers machine-learning studies. A key thread is the debate around DeVries et al. in Nature, whose deep network predicted aftershock locations with an AUC of 0.85. Mignan and Broccardo then showed a two-parameter logistic regression gets the same score, and their meta-analysis of 77 neural-network studies found that simple laws often match deep models. Reviews like Al Banna et al. also point out that studies use different datasets and metrics, so results are hard to compare. That pushed me to always compare against simple, physics-based baselines.

**Likely examiner questions**
- *Which of these are Scopus/JCR?* Nature, SRL and IEEE Access are JCR journals; the two IEEE conference papers are `[VERIFY: Scopus indexing]`.
- *What did you take from Mignan & Broccardo?* Never claim skill without a simple baseline. I use three.

---

## Slide 5: Literature survey (2/2): forecasting models and deep learning

**Rubric:** Literature Review & Theoretical Background

**On-slide text**
- ETAS (Ogata, 1988) is the standard short-term forecasting model
- Recent neural models beat ETAS only with large catalogs
- Reviews: richer ML catalogs may improve forecasts next
- Lab ML shows hidden precursors, not yet in natural faults

**Visual:** (b) A table (below).

**Data / table**
| Author & Year | Method | Dataset | Key finding | Limitation |
|---|---|---|---|---|
| Rouet-Leduc et al., 2017 (Geophys. Res. Lett.) | Machine learning on acoustic signal | Laboratory shear experiments | Predicts time to lab-fault failure accurately | Laboratory faults, not natural catalogs |
| Beroza, Segou & Mousavi, 2021 (Nature Commun.) | Perspective | ML-built earthquake catalogs | Unsupervised analysis of richer catalogs may improve forecasts fastest | No forecast model evaluated |
| Mousavi & Beroza, 2022 (Science) | Review of deep-learning seismology | Large seismic datasets | DL leads many seismology tasks; many subtleties | Mostly data processing, not forecasting |
| Dascher-Cousineau et al., 2023 (Geophys. Res. Lett.) | RECAST neural temporal point process | Synthetic data + Southern California catalog | Beats temporal ETAS when training set > 10⁴ events | Temporal only; needs long catalogs |
| Zlydenko et al., 2023 (Scientific Reports) | Neural encoder, spatio-temporal point process | Earthquake catalog, train/test splits `[VERIFY: region]` | > 4% information gain per earthquake over ETAS; 1000× faster | Rate forecasting; extra data needs further work |

**Speaker notes:** The second part covers forecasting models. The standard reference is the ETAS model from Ogata: earthquakes trigger aftershocks whose rate decays over time, following the Omori-Utsu law. Recent neural models, RECAST in 2023 and a neural encoder in Scientific Reports, report beating ETAS, but RECAST only when the training catalog has more than ten thousand events. Reviews in Science and Nature Communications say deep learning is powerful in seismology but must be applied carefully. My takeaway: a deep model has to beat ETAS on the same data, with honest evaluation, before we can claim progress.

**Likely examiner questions**
- *Did you implement ETAS?* Yes, a simplified ETAS fitted on my training data. It's one of my three baselines.
- *Why not a point-process model like RECAST?* My target is a grid-cell probability for a dashboard; point processes are future work.

---

## Slide 6: Conceptual and theoretical framework

**Rubric:** Literature Review & Theoretical Background

**On-slide text**
- Gutenberg-Richter: few large, many small earthquakes (b-value)
- Omori-Utsu and ETAS: earthquakes trigger decaying aftershock sequences
- Completeness: catalogs miss small events unevenly by region
- Laws become features; models output calibrated probabilities

**Visual:** (b) `assets/fig_conceptual_framework.png`: a diagram drawn with matplotlib; Mermaid source in `assets/diagrams/conceptual_framework.mmd`.

**Data / table**
| Law | Feature it motivates | Source |
|---|---|---|
| Gutenberg-Richter (1944) | b-value (90 d, 365 d), magnitude stats, M ≥ 4.5 counts | `scripts/03_build_features.py`; `outputs/03_features/03_data_dictionary.csv` |
| Omori-Utsu / ETAS (Ogata, 1988) | `omori_rate_own`, `omori_rate_nb`, decayed counts | same |
| Completeness Mc (Wiemer & Wyss, 2000) | per-cell `mc_cell` (max-curvature + 0.2) | same |

**Speaker notes:** This framework links seismology to my model. On the left are four well-known laws. Gutenberg-Richter says large events are exponentially rarer than small ones, which gives the b-value. Omori-Utsu and ETAS say earthquakes trigger aftershocks that fade over time and spread to nearby areas. Completeness reminds us that catalogs miss small events unevenly. Each law becomes a group of features computed only from past data. The models turn the features into a probability, which is calibrated and shown on the dashboard, and every model is judged against baselines built from the same laws.

**Likely examiner questions**
- *Why use physics laws as features rather than raw data?* They compress decades of seismology into signals a model can use with little data.
- *What is the b-value?* The slope of the log-count vs magnitude line, usually about 1.

---

## Slide 7: Research gaps and objectives

**Rubric:** Literature Review & Theoretical Background; Consistency with Objectives

**On-slide text**
- Five gaps from the surveyed limitations, each mapped to one objective
- (Table below)

**Visual:** (b) A table (below).

**Data / table**
| # | Gap (from table limitations) | Derived from | Objective |
|---|---|---|---|
| G1 | ML claims rarely tested against simple or physics baselines | Mignan & Broccardo 2019, 2020; Mallouhy 2019 | O1: compare every model with cell-rate, persistence and ETAS baselines, with confidence intervals |
| G2 | Results not comparable: different data, targets, metrics | Al Banna 2020; Azis 2020 | O2: one leak-free, reproducible pipeline with fixed-date splits and proper scoring rules (log-loss, Brier) |
| G3 | No calibrated short-term spatial probabilities | Azis 2020; Mallouhy 2019; DeVries 2018 | O3: calibrated P(M ≥ 4.5 within 1-7 days) per 1° cell, monotone in horizon |
| G4 | Deep-learning gains over ETAS depend on catalog size | Dascher-Cousineau 2023; Zlydenko 2023 | O4: test MLP, CNN, GRU, LSTM, Bi-LSTM vs trees and ETAS on a 21-month catalog |
| G5 | Research models rarely reach an operational early-warning tool | Beroza 2021; Rouet-Leduc 2017 | O5: deliver forecasts in a live web dashboard |

**Speaker notes:** I turned the limitations from the two literature tables into five gaps, and each gap became an objective. First, machine-learning results are often not compared with simple or physics-based baselines, so I compare everything with three baselines, including ETAS, and report confidence intervals. Second, studies are hard to compare, so I built one leak-free, reproducible pipeline with proper scoring rules. Third, few studies give calibrated short-term probabilities for every location. Fourth, it's unclear whether deep learning beats ETAS on short catalogs. Fifth, research models rarely reach an operational tool, so I also built a dashboard.

**Likely examiner questions**
- *Are these objectives in your original proposal?* The proposal set models, tools and the dashboard; O1-O4 refine how to evaluate them (see the Objectives vs Progress slide).
- *What is a proper scoring rule?* A score, like log-loss, that is best only when the predicted probabilities are honest.

---

## Slide 8: Methodology: the pipeline

**Rubric:** Research Design / Project Plan

**On-slide text**
- Seven numbered, reproducible stages from download to report
- Features use only past data (checked: zero leakage found)
- Fixed-date train / validation / test with 7-day gaps
- Best model chosen on validation, never on test
- Same code feeds the live dashboard

**Visual:** (b) `assets/fig_pipeline.png`; Mermaid source in `assets/diagrams/pipeline.mmd`.

**Data / table**
| Item | Value | Source |
|---|---|---|
| Stages | `01_fetch_data.py` … `07_generate_report.py` | `scripts/` |
| Leakage check | 875 feature values identical with future events removed | Verified during development (commit `e40067e`, message) |
| Selection rule | lowest validation log-loss | `outputs/04_models/04_model_registry.json`; `outputs/05_metrics/05_best_model.json` |

**Speaker notes:** Here's the whole method as one pipeline. Stage one downloads the catalogue from the USGS API and updates it without duplicates. Stage two cleans it, and stage three builds features on a one-degree grid. Stage four trains nine models and calibrates them. Stage five scores them on a held-out test period against three baselines, stage six retrains at ten past dates as a backtest, and stage seven writes the report. Two rules keep it honest: every feature uses only data up to the forecast day, and the best model is picked on validation data, never on the test set.

**Likely examiner questions**
- *How did you check for leakage?* I recomputed features with all future events deleted; all 875 sampled values stayed identical.
- *Why 7-day gaps?* Labels look up to 7 days ahead, so the gap stops training labels from seeing test events.

---

## Slide 9: Methodology: models and forecasting design

**Rubric:** Research Design / Project Plan; Analysis & Interpretation

**On-slide text**
- Proposal models: AdaBoost + Decision Tree, AdaBoost + Random Forest, XGBoost
- Added: LightGBM and five TensorFlow nets (MLP, CNN, GRU, LSTM, Bi-LSTM)
- Hazard output: risk can only grow with forecast horizon
- Calibration maps scores to true probabilities
- Baselines: cell base rate, persistence, ETAS

**Visual:** (b) `assets/fig_model_architecture.png`; Mermaid source in `assets/diagrams/model_architecture.mmd`.

**Data / table**
| Model | Horizon handling | Validation log-loss | Source |
|---|---|---|---|
| Neural net: GRU | multi-horizon hazard | 0.09941 | `outputs/04_models/04_model_registry.json` |
| Neural net: Bi-LSTM | multi-horizon hazard | 0.09945 | same |
| Neural net: LSTM | multi-horizon hazard | 0.09964 | same |
| Neural net: MLP | multi-horizon hazard | 0.09974 | same |
| Neural net: 1D-CNN | multi-horizon hazard | 0.09975 | same |
| LightGBM | cumulative | 0.10112 | same |
| XGBoost | hazard (discrete-time survival) | 0.10159 | same |
| AdaBoost + Decision Tree | cumulative | 0.10615 | same |
| AdaBoost + Random Forest | cumulative | 0.10757 | same |

**Speaker notes:** I kept the three models from my proposal and added LightGBM plus five neural networks in TensorFlow. All networks share the design shown: tabular features go through dense layers, the last 30 days of activity go through a GRU, LSTM, Bi-LSTM or 1D-CNN, and the output is seven daily hazards. Turning hazards into "probability by day h" guarantees the risk never decreases as the window grows. Each model is then calibrated so a predicted 10 percent really means about 10 percent. The tree models' settings came from a random search on part of the training period. The table shows the validation scores used to pick the best model.

**Likely examiner questions**
- *What is a hazard?* The chance the first event happens on day d, given none before; the probabilities multiply up.
- *Why calibrate?* Weighted models over-predicted about 7 to 9 times. Calibration fixes the scale without changing the ranking.

---

## Slide 10: Tools and technologies

**Rubric:** Research Design / Project Plan

**On-slide text**
- Python 3.14: pandas, NumPy, SciPy for data and statistics
- scikit-learn, XGBoost, LightGBM for classical and boosted models
- TensorFlow / Keras for the neural networks
- matplotlib, seaborn for charts; Flask + Google Maps for the dashboard
- Git, pytest (34 tests, 100% coverage) for reproducibility

**Visual:** (b) Optional grid of tool logos (designer); no chart needed.

**Data / table**
| Tool | Why chosen | Source |
|---|---|---|
| pandas 3.0.5, NumPy 2.5.2, SciPy 1.18.1 | Fast tables; ETAS likelihood fitting | `requirements.txt` |
| scikit-learn 1.9.1 | AdaBoost, calibration, metrics (proposal tool) | `requirements.txt`; `docs/project_proposal.pptx` slide 5 |
| XGBoost 3.4.1, LightGBM 4.7.0 | Strong on tabular data; monotone constraints | `requirements.txt` |
| TensorFlow 2.22.0rc0 (Keras 3) | Proposal lists TensorFlow/Keras; only build for Python 3.14 is a release candidate | `requirements.txt` |
| pyarrow 26.0.0 | Compact parquet feature matrix | `requirements.txt` |
| Flask 3.1.3, pytest 8.3.4 | Proposal deployment choice; automated tests | `requirements.txt` |

**Speaker notes:** Everything is in Python. Pandas, NumPy and SciPy handle data and statistics; SciPy fits the ETAS baseline. scikit-learn provides AdaBoost, calibration and metrics, which my proposal named. XGBoost and LightGBM are the strongest methods for tabular data and support the monotone constraint I use. For deep learning I used TensorFlow with Keras, also from my proposal. One honest note: for Python 3.14 the only TensorFlow build is a release candidate. The dashboard uses Flask with Google Maps. All versions are pinned, and the dashboard code has 34 automated tests.

**Likely examiner questions**
- *Why not Jupyter notebooks?* Numbered scripts are reproducible end to end and testable.
- *Is a release-candidate TensorFlow a risk?* It's documented; the same Keras code can run on another backend if needed.

---

## Slide 11: Data collection and sampling plan

**Rubric:** Data Collection Progress; Research Design / Project Plan

**On-slide text**
- Source: USGS ComCat via the official FDSN web API
- Window: 1 Jan 2025 to 21 Oct 2026, all magnitudes, earthquakes only
- Incremental updates; duplicates resolved by event ID
- Sampling unit: one 1° cell × one day × seven horizons
- Fixed-date split, 7-day purge gaps between parts

**Visual:** (a) `assets/fig_split_timeline.png`, from `outputs/04_models/04_split_summary.json`.

**Data / table**
| Split | Dates | Cell-days | Positive rate | Source |
|---|---|---|---|---|
| Train | 01 Jan 2025 - 24 Mar 2026 | 123,143 | 3.04% | `outputs/04_models/04_split_summary.json` |
| Validation | 01 Apr 2026 - 08 Jul 2026 | 31,794 | 3.18% | same |
| Test | 16 Jul 2026 - 14 Oct 2026 | 33,294 | 3.31% | same |
| Raw events fetched | 246,473 | n/a | n/a | `outputs/02_processed/02_cleaning_report.json` |

**Speaker notes:** My data is the USGS earthquake catalogue, downloaded with my own script through the official API. It covers January 2025 to October 2026, about 21 months, all magnitudes. The script updates incrementally and resolves duplicates by event ID, so re-running it is safe. My sampling unit is one grid cell on one day, asked seven questions: will there be a 4.5-plus event within one day, two days, and so on up to seven. I split the data by fixed dates into train, validation and test, with a seven-day gap between parts so no label leaks across. The test period is the most recent three months.

**Likely examiner questions**
- *Why not a random split?* Random splits leak the future into training; time series need chronological splits.
- *Is 21 months enough?* For ETAS-level skill, yes; longer catalogs would mainly help the deep models (Dascher-Cousineau 2023).

---

## Slide 12: Data description

**Rubric:** Data Collection Progress

**On-slide text**
- 246,453 clean events; only 20 rows dropped (missing magnitude)
- 383 active cells (≥ 50 events) cover 90% of events
- 192,736 cell-days → 1,349,152 labelled examples, 3.1% positive
- 42 causal features: counts, magnitudes, b-values, Omori, priors, depth
- Preprocessing: dedupe, UTC, bounds check, sort, causal cell entry

**Visual:** (a) `assets/fig_positive_rate_by_horizon.png`, from `outputs/03_features/03_feature_engineering_report.json`. The data samples below are tables.

**Data / table**

*Summary*
| Item | Value | Source |
|---|---|---|
| Clean events | 246,453 (20 removed: missing mag/magType) | `outputs/02_processed/02_cleaning_report.json` |
| Cells with any event / modelled | 4,689 / 383 (298 by training end + 85 joined later) | `outputs/03_features/03_feature_engineering_report.json` |
| Event coverage of modelled cells | 89.95% | same |
| Examples / positives | 1,349,152 / 41,997 (3.11%) | same |
| Features | 42 + 14 missing-value flags (+ horizon_day for trees) | `outputs/04_models/04_feature_columns.json` |

*Sample of raw data* (last 5 M ≥ 4.5 rows; from `outputs/02_processed/02_cleaned_catalog.csv`)
| time (UTC) | lat | lon | depth km | mag | type | place |
|---|---|---|---|---|---|---|
| 2026-10-21 01:04 | 35.7245 | 139.9836 | 90.3 | 4.5 | mb | 2 km N of Honchō, Japan |
| 2026-10-21 01:20 | 4.5985 | -82.7031 | 10.0 | 5.0 | mww | south of Panama |
| 2026-10-21 04:23 | -14.0350 | 165.8331 | 10.0 | 4.7 | mb | 173 km NW of Port-Olry, Vanuatu |
| 2026-10-21 07:44 | -7.5619 | 128.1355 | 122.7 | 5.1 | mb | 164 km NE of Lospalos, Timor Leste |
| 2026-10-21 08:37 | 13.0297 | 125.5898 | 10.0 | 5.2 | mb | 68 km NE of Cabatuan, Philippines |

*Sample of the feature matrix* (from `outputs/03_features/03_feature_matrix.parquet`)
| day | cell | events 30d | M4.5+ 30d | Omori rate | 7-day hit rate | b (365d) | y (1 d) | y (7 d) |
|---|---|---|---|---|---|---|---|---|
| 2025-02-14 | 65.5, -168.5 | 30 | 1 | 0.345 | 0.184 | 0.614 | 0 | 1 |
| 2025-02-15 | 65.5, -168.5 | 31 | 1 | 0.314 | 0.179 | 0.614 | 1 | 1 |
| 2026-10-14 | 69.5, -143.5 | 4 | 0 | 0.009 | 0.000 | 0.474 | 0 | 0 |

**Speaker notes:** After cleaning I have 246,453 events; only 20 rows were dropped, for missing magnitude. I model the 383 one-degree cells that have at least 50 events. A cell enters only once it has 50 events, so the choice never uses future data. Those cells hold 90 percent of all events. That gives about 1.35 million labelled examples, of which only 3.1 percent are positive, so this is a rare-event problem. The chart shows that the chance rises from 1.1 percent for one day to 4.9 percent for seven days. The tables show real rows: raw events at the top, and model inputs with their labels below.

**Likely examiner questions**
- *Why 1° cells?* It's a balance between enough events per cell and useful location detail (about 111 km).
- *What is "causal cell entry"?* A cell joins the model only after it has reached 50 events, so no future information is used.

---

## Slide 13: Data exploration

**Rubric:** Data Collection Progress; Analysis & Interpretation

**On-slide text**
- Modelled cells follow plate boundaries: Alaska, Japan, Indonesia, Andes
- 85 cells joined later as new sequences started
- About 11,000 events per month; M4.5+ about 500-1,300
- July 2025 spike shows a large aftershock sequence

**Visual:** (a) `assets/fig_active_cells_map.png` (main) and `assets/fig_events_per_month.png` (secondary), both from `outputs/02_processed/02_cleaned_catalog.csv` and `outputs/03_features/03_active_cells.csv`.

**Data / table**
| Item | Value | Source |
|---|---|---|
| Cells active by end of training | 298 | `outputs/03_features/03_active_cells.csv` (`kind = static`) |
| Cells that joined later | 85 | same (`kind = joined`) |
| Monthly counts | see chart | `outputs/02_processed/02_cleaned_catalog.csv` |

**Speaker notes:** The map shows where the model works. Grey dots are every recorded earthquake, and they trace the plate boundaries. Blue dots are cells active by the end of training; orange dots are cells that joined later when new sequences started, for example in Indonesia and the Pacific. Dense blue clusters in the western US and Alaska come from dense local networks that record many small events. The monthly chart shows about 11,000 events a month; the July 2025 spike in large events is a big aftershock sequence. Bursts like that are exactly what short-term forecasting tries to capture.

**Likely examiner questions**
- *Why so many cells in the US?* Dense regional networks record many small events; I account for this with per-cell completeness features.
- *Do you model the oceans?* Only cells with at least 50 events. Quiet areas would add almost no information.

---

## Slide 14: Project timeline

**Rubric:** Research Design / Project Plan

**On-slide text**
- Proposal on 29 Aug 2026; pipeline built from 11 Sep
- Done: models, dashboard, calibration, baselines, leak-free refresh, deep learning
- Pending: weekly rolling evaluation, dashboard alerts, final report
- Dates come from git commit history

**Visual:** (a) `assets/fig_gantt.png`, from git history (`git log`) plus the proposal file date.

**Data / table**
| Milestone | Date | Source |
|---|---|---|
| Proposal | 29 Aug 2026 | file date of `docs/project_proposal.pptx` |
| Pipeline + 3 models | 11 Sep 2026 | git commit `f41d90a` |
| Multi-horizon target | 28-30 Sep 2026 | commits `fb6c8e2`, `f238509` |
| Baselines, calibration | 18-21 Oct 2026 | commits `376ce50`, `c793df3` |
| Leak-free refresh, deep learning, CIs | 21-22 Oct 2026 | commits `9d31abc`, `e40067e`, `46b27e4` |
| Pending tasks | `[MISSING: your planned dates]` | n/a |

**Speaker notes:** This Gantt chart is built from my git history, so the completed dates are real commit dates. I proposed the project at the end of August and built the first full pipeline in September, including the three proposal models and a first dashboard. In October I added baselines and calibration, rebuilt the pipeline to remove data leakage, added new features and deep learning, and computed confidence intervals. Three items are pending: a weekly rolling evaluation, the dashboard's alert and comparison features, and the final report. I still need to fix exact dates for those.

**Likely examiner questions**
- *Why did evaluation take so long?* Fixing leakage and adding baselines changed what the numbers mean; that was worth the time.
- *What is the riskiest pending item?* Dashboard features; they depend on a Google Maps key.

---

## Slide 15: Results: model comparison on the test period

**Rubric:** Analysis & Interpretation

**On-slide text**
- Neural nets and boosted trees are the top group
- Best (GRU): ROC-AUC 0.923, PR-AUC 0.353, log-loss 0.0943
- ETAS baseline is close: 0.914, 0.339, 0.0969
- AdaBoost models (proposal) fall below ETAS
- Random guessing PR-AUC would equal the 3.3% event rate

**Visual:** (a) `assets/fig_model_comparison.png`, from `outputs/05_metrics/05_evaluation_metrics.json` and `outputs/05_metrics/05_baseline_metrics.json`.

**Data / table** (test 16 Jul - 14 Oct 2026, 233,058 examples, 3.31% positive)
| Forecast | ROC-AUC | PR-AUC | Brier | Log-loss |
|---|---|---|---|---|
| Neural net: GRU (selected) | 0.9231 | 0.3526 | 0.0257 | 0.0943 |
| Neural net: LSTM | 0.9229 | 0.3493 | 0.0258 | 0.0945 |
| XGBoost | 0.9228 | 0.3432 | 0.0259 | 0.0949 |
| LightGBM | 0.9205 | 0.3495 | 0.0260 | 0.0954 |
| AdaBoost + Decision Tree | 0.9067 | 0.2364 | 0.0271 | 0.1002 |
| AdaBoost + Random Forest | 0.9046 | 0.2626 | 0.0274 | 0.1022 |
| ETAS baseline | 0.9143 | 0.3388 | 0.0261 | 0.0969 |
| Persistence baseline | 0.8924 | 0.2060 | 0.0284 | 0.1062 |
| Cell base-rate baseline | 0.8372 | 0.1351 | 0.0318 | 0.1253 |

Sources: `outputs/05_metrics/05_evaluation_metrics.json`, `05_baseline_metrics.json`, `05_best_model.json`.

**Speaker notes:** These are results on the last three months, which no model saw during training or selection. Blue bars are neural networks, orange boosted trees, green AdaBoost, and grey the baselines. The GRU network, chosen on validation data, has the best scores: ROC-AUC 0.923, PR-AUC 0.353 and log-loss 0.094. For PR-AUC, random guessing would score only 0.033, the event rate. But the ETAS baseline is close behind, and both AdaBoost models from my proposal score below ETAS. Machine learning helps here, but the margin over good seismology is small.

**Likely examiner questions**
- *Why is PR-AUC so much lower than ROC-AUC?* With 3% positives, PR-AUC punishes false alarms; 0.35 is about 10 times random.
- *Why did AdaBoost do worse?* It was refit on a 25% sample with its earlier tuned settings (its full grid search took about 52 hours). AdaBoost's reweighting also concentrates on hard, noisy positives, which hurts on rare, clustered events.

---

## Slide 16: Results: is the improvement real? (confidence intervals)

**Rubric:** Analysis & Interpretation

**On-slide text**
- Week-block bootstrap: 200 resamples of 14 test weeks
- GRU beats ETAS on log-loss: −0.0026 [−0.0045, −0.0007]
- Ranking better too: ROC-AUC +0.0089 [+0.0045, +0.0135]
- PR-AUC and Brier gains not significant
- AdaBoost significantly worse than ETAS

**Visual:** (a) `assets/fig_ci_vs_etas.png`, from `outputs/05_metrics/05_bootstrap_ci.csv`.

**Data / table** (difference to ETAS; 95% CI; < 0 better for log-loss/Brier, > 0 better for AUCs)
| Forecast | Log-loss | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|
| GRU | −0.0026 [−0.0045, −0.0007] ✓ | +0.0089 [+0.0045, +0.0135] ✓ | +0.0137 [−0.0059, +0.0303] | −0.0004 [−0.0008, +0.0001] |
| LSTM | −0.0025 [−0.0043, −0.0005] ✓ | +0.0086 [+0.0045, +0.0133] ✓ | n.s. | n.s. |
| XGBoost | −0.0020 [−0.0043, −0.0000] ✓ | +0.0086 [+0.0041, +0.0133] ✓ | n.s. | n.s. |
| LightGBM | −0.0016 [−0.0043, +0.0011] | +0.0062 [+0.0005, +0.0123] ✓ | n.s. | n.s. |
| AdaBoost + DT | +0.0033 [+0.0006, +0.0063] ✗ | −0.0076 [−0.0139, −0.0025] ✗ | −0.1024 [−0.1342, −0.0667] ✗ | +0.0010 [+0.0003, +0.0018] ✗ |

Source: `outputs/05_metrics/05_bootstrap_ci.csv` (✓ = interval excludes 0 in the model's favour; ✗ = significantly worse; n.s. = not significant).

**Speaker notes:** Small differences can be luck, so I checked with a bootstrap. Earthquakes cluster in time, so I resampled whole weeks of the test period 200 times instead of single rows. Each line shows how much better or worse a model is than ETAS, with a 95 percent interval. For the GRU and LSTM the log-loss interval lies fully on the better side, and ROC-AUC improves significantly too. However, the PR-AUC and Brier differences are not significant. So the honest conclusion is: a small but real improvement over ETAS, not a breakthrough. The AdaBoost models are significantly worse than ETAS.

**Likely examiner questions**
- *Why a week-block bootstrap?* Rows in the same week share aftershock sequences; resampling rows separately would make the intervals too narrow.
- *Is 14 weeks enough?* It's a limitation; the weekly rolling evaluation (pending) will widen the evidence.

---

## Slide 17: Results: calibration and forecast horizon

**Rubric:** Analysis & Interpretation

**On-slide text**
- Raw weighted models over-predicted: LightGBM mean 0.24 vs 0.033 real
- After calibration every model averages 3.2-3.6%
- Skill rises with horizon: PR-AUC 0.25 (1 day) → 0.39 (7 days)
- GRU stays above ETAS at every horizon

**Visual:** (a) `assets/fig_calibration_effect.png` (from `outputs/05_metrics/05_calibration_effect.csv`) and `assets/fig_horizon_skill.png` (from `outputs/05_metrics/05_metrics_by_horizon.csv`), side by side.

**Data / table**
| Model | Raw mean prediction | Calibrated mean | Raw Brier → calibrated | Source |
|---|---|---|---|---|
| LightGBM | 0.2399 | 0.0331 | 0.1340 → 0.0260 | `outputs/05_metrics/05_calibration_effect.csv` |
| AdaBoost + DT | 0.2746 | 0.0340 | 0.1108 → 0.0271 | same |
| AdaBoost + RF | 0.2990 | 0.0320 | 0.1269 → 0.0274 | same |
| GRU | 0.0321 | 0.0359 | 0.0258 → 0.0257 | same |
| Actual event rate | 0.0331 | n/a | n/a | same |

| Horizon (days) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| GRU PR-AUC | 0.251 | 0.280 | 0.310 | 0.338 | 0.361 | 0.376 | 0.395 |
| ETAS PR-AUC | 0.248 | 0.276 | 0.302 | 0.326 | 0.343 | 0.361 | 0.378 |
| Event rate | 0.011 | 0.020 | 0.027 | 0.034 | 0.041 | 0.047 | 0.053 |

Source: `outputs/05_metrics/05_metrics_by_horizon.csv`.

**Speaker notes:** Two more results. Left: calibration. Models trained with class weighting predicted far too high: LightGBM averaged 24 percent when the real rate is 3.3 percent. After calibration on validation data, every model averages close to the true rate, so its numbers can be read as real probabilities. The neural networks were almost calibrated already. Right: performance by horizon. Longer windows are easier, so PR-AUC rises from 0.25 for one day to 0.39 for seven days, and the GRU stays slightly above ETAS at every horizon, always far above random guessing.

**Likely examiner questions**
- *Which calibration method?* Platt scaling or isotonic regression, chosen on a hold-out inside validation.
- *Why does day 1 score lower?* Fewer events fall in one day, so it's a harder, rarer target.

---

## Slide 18: Results: backtest and what the model uses

**Rubric:** Analysis & Interpretation

**On-slide text**
- Retrained from scratch at 10 dates in the test period
- Mean ROC-AUC 0.912 ± 0.020; PR-AUC 0.29 vs 0.03 random
- Top-10 riskiest cells: 25% had an M4.5+ event
- Model relies most on recent magnitude level and Omori intensity

**Visual:** (a) `assets/fig_backtest.png` (from `outputs/06_backtest/06_backtest_per_date.csv`) and `assets/fig_feature_importance.png` (from `outputs/04_models/04_model_lightgbm.pkl`).

**Data / table**
| Item | Value | Source |
|---|---|---|
| Cutoffs | 10 dates, 23 Jul - 11 Oct 2026 | `outputs/06_backtest/06_backtest_summary.json` |
| Mean ROC-AUC | 0.9119 (std 0.0199, min 0.8864, max 0.9371) | same |
| Mean PR-AUC vs base rate | 0.2915 vs 0.0305 | same |
| Mean Brier | 0.0252 | same |
| Precision in top-10 cells | 25.3% | same |
| Top features (LightGBM gain) | rolling_mean_mag_90d 65.0%, omori_rate_own 4.7%, omori_rate_nb 3.3%, sig_rate_hist 3.0% | `outputs/04_models/04_model_lightgbm.pkl` |

**Speaker notes:** The backtest simulates real use: at ten dates I retrain the model on everything known up to that day and forecast the next week. Average ROC-AUC is 0.91, and PR-AUC is about nine times random guessing. Of the ten cells flagged as riskiest each time, a quarter really had a magnitude 4.5-plus event within the window. On the right, the LightGBM model relies mostly on the average magnitude recorded in the last 90 days. That mainly tells it whether a cell is monitored by global or local networks, so it is partly a data-completeness signal. Next come the Omori aftershock-intensity features, as seismology predicts.

**Likely examiner questions**
- *Is "mean magnitude" really a precursor?* Mostly no; it reflects catalog completeness, which I state openly.
- *Why is the backtest lower than the test result?* Each refit holds out 15% of its data for calibration and sees different weeks.

---

## Slide 19: Discussion

**Rubric:** Analysis & Interpretation

**On-slide text**
- ML adds small, statistically real skill over ETAS
- Gains come mostly from the joint 7-horizon hazard head
- Sequence layers (GRU/LSTM) add little over a plain MLP
- Calibration was the biggest practical fix
- Limits: 21-month catalog, 14 test weeks, 1° grid

**Visual:** (b) None needed, or reuse a crop of `assets/fig_ci_vs_etas.png`.

**Data / table**
| Comparison | Value | Source |
|---|---|---|
| GRU vs MLP, test log-loss | 0.0943 vs 0.0949 | `outputs/05_metrics/05_evaluation_metrics.json` |
| GRU vs ETAS, test log-loss | 0.0943 vs 0.0969 | same + `05_baseline_metrics.json` |
| Fitted ETAS α, p | 0.1, 1.3 | `outputs/05_metrics/05_baseline_metrics.json` |

**Speaker notes:** What do the results mean? First, machine learning does beat the ETAS baseline, but by a small margin that is statistically real only for log-loss and ranking. That matches the literature: Mignan and Broccardo warned that simple models often match complex ones. Second, the plain MLP is almost as good as the GRU, so most of the deep-learning gain comes from predicting all seven horizons together with a hazard output, not from reading sequences. Third, calibration mattered most in practice: it turned overconfident scores into honest probabilities. The main limits are a short catalog, only 14 test weeks, and a coarse grid.

**Likely examiner questions**
- *So is deep learning worth it?* Slightly, here; with longer catalogs the literature suggests larger gains.
- *Fitted ETAS α = 0.1 seems low?* It sits at the lower edge of the search grid (0.1-1.0). On a 1° grid with daily bins, event counts matter more than magnitude weighting. It's a simplified ETAS, and a full point-process fit is future work.

---

## Slide 20: Objectives vs progress

**Rubric:** Consistency with Objectives

**On-slide text**
- Most objectives complete; dashboard and rolling evaluation partial
- IRIS waveform data was dropped (catalog-only scope)
- (Table below)

**Visual:** (b) A table (below).

**Data / table**
| Objective | What was done | Status | Evidence slide |
|---|---|---|---|
| Collect & preprocess USGS data (proposal) | 246,453 clean events, incremental fetch | Complete | 11, 12 |
| Use IRIS seismic data (proposal) | Not used; project limited to the USGS catalog | Dropped (scope) | 11 |
| Train AdaBoost-DT, AdaBoost-RF, XGBoost (proposal) | All trained, tuned, calibrated, compared | Complete | 9, 15 |
| O1 Compare with baselines + CIs | 3 baselines, week-block bootstrap | Complete | 15, 16 |
| O2 Leak-free reproducible pipeline | Causal features, fixed-date purged splits, tests | Complete | 8, 11 |
| O3 Calibrated 1-7 day probabilities | Calibration + monotone hazard outputs | Complete | 17 |
| O4 Deep learning vs trees vs ETAS (TensorFlow) | MLP, CNN, GRU, LSTM, Bi-LSTM | Complete | 9, 15, 16 |
| O5 Early-warning dashboard (Flask) | Map, horizon slider, magnitude readout | Partial: alerts, top-risk table, model panel pending | 22 |
| Rolling evaluation | 10-date backtest done; weekly rolling pending | Partial | 18 |

Sources: `docs/project_proposal.pptx` (slides 3-5); `outputs/` folders as cited on each evidence slide.

**Speaker notes:** This table maps every objective to the work done and the slide with the evidence. The data pipeline, the three proposal models, the baselines with confidence intervals, the leak-free design, calibrated multi-day probabilities and the deep-learning comparison are complete. One proposal item changed: I planned to use IRIS waveform data as well, but I limited the project to the USGS catalog, because the forecasting target and baselines are catalog-based. Two items are partial: the dashboard works, but the alert banner and comparison panels are pending, and the weekly rolling evaluation will extend the 10-date backtest.

**Likely examiner questions**
- *Why drop IRIS?* Waveforms need a different, much heavier pipeline; catalog forecasting already met the objectives.
- *Is the scope still what you proposed?* Yes; the same target and models, with stronger evaluation added.

---

## Slide 21: Concluding remarks

**Rubric:** Consistency with Objectives; Analysis & Interpretation

**On-slide text**
- Built a leak-free, reproducible forecasting pipeline on 21 months of USGS data
- Best model (GRU): ROC-AUC 0.923, PR-AUC 0.353, calibrated
- Small but significant log-loss gain over ETAS
- Proposal's AdaBoost models underperform the physics baseline
- Honest evaluation matters as much as model choice

**Visual:** (b) None; optionally three "hero numbers": 0.923 · 0.353 · −0.0026 vs ETAS.

**Data / table**
| Value | Source |
|---|---|
| GRU ROC-AUC 0.9231 [0.9125, 0.9322], PR-AUC 0.3526 [0.2968, 0.4119] | `outputs/05_metrics/05_bootstrap_ci.csv` |
| Log-loss vs ETAS −0.0026 [−0.0045, −0.0007] | same |

**Speaker notes:** To conclude: I built a complete, reproducible system that turns the public USGS catalog into calibrated one-to-seven-day earthquake probabilities for 383 active regions. The best model, a GRU network, reaches ROC-AUC 0.92 and PR-AUC 0.35, about ten times random guessing. Compared with ETAS, the standard seismology model, it is better in a small but statistically real way. The AdaBoost models from my original proposal do worse than ETAS. My main lesson is that careful evaluation, with no leakage, proper baselines and confidence intervals, matters as much as the choice of model.

**Likely examiner questions**
- *What's your single key contribution?* A fair, leak-free comparison of ML and deep learning against ETAS, with calibrated, multi-horizon output.
- *Would you deploy it?* As decision support with uncertainty shown, not as a deterministic warning.

---

## Slide 22: Future scope and applications

**Rubric:** Consistency with Objectives; Presentation & Clarity

**On-slide text**
- Dashboard: alert banner, top-risk table, model comparison, recent quakes
- Weekly rolling evaluation with longer confidence windows
- Longer catalogs and finer regional grids (e.g. Japan, California)
- Neural point-process models (RECAST-style) vs ETAS
- Applications: risk awareness, emergency planning, insurance triage

**Visual:** (c) **Screenshot you must take:** run `cd webapp`, then `py -3.14 app.py`, and open http://127.0.0.1:5000. Capture the full browser window showing the map with highlighted cells and the "Select future date" slider at 7 days. This first needs your Google Maps key in `webapp/.google_maps_key`. Save it as `assets/screenshot_dashboard.png`.

**Data / table**
| Item | Source |
|---|---|
| Pending dashboard features | `PROJECT_HANDOFF.md`; previous report's drift note in `outputs/07_report/07_final_report.md` |
| RECAST reference | Dascher-Cousineau et al., 2023 |

**Speaker notes:** Next steps. First, finish the dashboard: an early-warning banner when risk is unusually high, a table of the riskiest cells, a panel comparing models, and an overlay of recent earthquakes. Second, a weekly rolling evaluation to tighten the confidence intervals. Third, longer catalogs and finer grids for well-monitored regions like Japan or California, where the literature suggests deep models gain the most. Fourth, compare against neural point-process models like RECAST. Applications include public risk awareness, planning emergency resources, and quickly screening insurance exposure after large events.

**Likely examiner questions**
- *Could this run in real time?* Yes; the dashboard recomputes today's features from the latest catalog and the fetch script updates it incrementally.
- *What would most improve accuracy?* Longer catalogs and regional grids.

---

## Slide 23: References (IEEE style)

**Rubric:** Literature Review & Theoretical Background

**On-slide text** (small font; two columns)

[1] P. M. R. DeVries, F. Viégas, M. Wattenberg, and B. J. Meade, "Deep learning of aftershock patterns following large earthquakes," *Nature*, vol. 560, pp. 632-634, 2018, doi: 10.1038/s41586-018-0438-y.
[2] A. Mignan and M. Broccardo, "One neuron versus deep learning in aftershock prediction," *Nature*, vol. 574, pp. E1-E3, 2019, doi: 10.1038/s41586-019-1582-8.
[3] R. Mallouhy, C. Abou Jaoude, C. Guyeux, and A. Makhoul, "Major earthquake event prediction using various machine learning algorithms," in *Proc. Int. Conf. Information and Communication Technologies for Disaster Management (ICT-DM)*, 2019, pp. 1-7, doi: 10.1109/ICT-DM47966.2019.9032983.
[4] A. Mignan and M. Broccardo, "Neural network applications in earthquake prediction (1994-2019): Meta-analytic and statistical insights on their limitations," *Seismological Research Letters*, vol. 91, pp. 2330-2342, 2020, doi: 10.1785/0220200021.
[5] M. H. Al Banna, K. A. Taher, M. S. Kaiser, M. Mahmud *et al.*, "Application of artificial intelligence in predicting earthquakes: State-of-the-art and future challenges," *IEEE Access*, vol. 8, pp. 192880-192923, 2020, doi: 10.1109/ACCESS.2020.3029859.
[6] M. F. A. Azis, F. Darari, and M. R. Septyandy, "Time series analysis on earthquakes using EDA and machine learning," in *Proc. Int. Conf. Advanced Computer Science and Information Systems (ICACSIS)*, 2020, doi: 10.1109/ICACSIS51025.2020.9263188.
[7] B. Rouet-Leduc *et al.*, "Machine learning predicts laboratory earthquakes," *Geophysical Research Letters*, vol. 44, pp. 9276-9282, 2017, doi: 10.1002/2017GL074677.
[8] G. C. Beroza, M. Segou, and S. M. Mousavi, "Machine learning and earthquake forecasting—next steps," *Nature Communications*, vol. 12, 2021, doi: 10.1038/s41467-021-24952-6.
[9] S. M. Mousavi and G. C. Beroza, "Deep-learning seismology," *Science*, vol. 377, 2022, doi: 10.1126/science.abm4470.
[10] K. Dascher-Cousineau, O. Shchur, E. E. Brodsky, and S. Günnemann, "Using deep learning for flexible and scalable earthquake forecasting," *Geophysical Research Letters*, vol. 50, 2023, doi: 10.1029/2023GL103909.
[11] O. Zlydenko, G. Elidan, A. Hassidim, D. Kukliansky *et al.*, "A neural encoder for earthquake rate forecasting," *Scientific Reports*, vol. 13, 2023, doi: 10.1038/s41598-023-38033-9.
[12] Y. Ogata, "Statistical models for earthquake occurrences and residual analysis for point processes," *J. American Statistical Association*, vol. 83, pp. 9-27, 1988, doi: 10.1080/01621459.1988.10478560.
[13] B. Gutenberg and C. F. Richter, "Frequency of earthquakes in California," *Bull. Seismological Society of America*, vol. 34, pp. 185-188, 1944, doi: 10.1785/BSSA0340040185.
[14] P. A. Reasenberg and L. M. Jones, "Earthquake hazard after a mainshock in California," *Science*, vol. 243, pp. 1173-1176, 1989, doi: 10.1126/science.243.4895.1173.
[15] S. Wiemer and M. Wyss, "Minimum magnitude of completeness in earthquake catalogs: Examples from Alaska, the Western United States, and Japan," *Bull. Seismological Society of America*, vol. 90, pp. 859-869, 2000, doi: 10.1785/0119990114. `[VERIFY: second author; Crossref lists only Wiemer]`
[16] T. H. Jordan *et al.*, "Operational earthquake forecasting: State of knowledge and guidelines for utilization," *Annals of Geophysics*, vol. 54, no. 4, 2011, doi: 10.4401/ag-5350.
[17] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD*, 2016, pp. 785-794, doi: 10.1145/2939672.2939785.
[18] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017. `[VERIFY: no DOI; cite the proceedings URL]`
[19] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735-1780, 1997, doi: 10.1162/neco.1997.9.8.1735.
[20] K. Cho *et al.*, "Learning phrase representations using RNN encoder-decoder for statistical machine translation," in *Proc. EMNLP*, 2014, pp. 1724-1734, doi: 10.3115/v1/D14-1179.
[21] J. D. Singer and J. B. Willett, "It's about time: Using discrete-time survival analysis to study duration and the timing of events," *J. Educational Statistics*, vol. 18, pp. 155-195, 1993, doi: 10.3102/10769986018002155.
[22] A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd ICML*, 2005, pp. 625-632, doi: 10.1145/1102351.1102430.
[23] U.S. Geological Survey, "ANSS Comprehensive Earthquake Catalog (ComCat) / FDSN Event Web Service," https://earthquake.usgs.gov/fdsnws/event/1/, accessed 21 Oct 2026.
[24] Prior work this project extends: Ch. Bhavya Meghana, B. Neelima Chowdary, V. Komala and M. Harsha Vardhan, "An Automatic Earthquake Forecasting System Using Machine Learning Approach," B.Tech project report, JNTU-GV College of Engineering, Vizianagaram, 2023 (unpublished). `[VERIFY: confirm with your guide how to cite]`

**Visual:** None.

**Data / table:** All DOIs [1]-[17] and [19]-[22] were checked against Crossref on 22 Oct 2026; authors of [6] and [10]-[11] were cross-checked on Semantic Scholar.

**Speaker notes:** These are my references. The machine-learning and forecasting papers in my literature tables are from Nature, Science, Nature Communications, Geophysical Research Letters, Seismological Research Letters, Scientific Reports and IEEE. The theory references cover the Gutenberg-Richter law, ETAS, aftershock hazard and catalog completeness, and the method references cover XGBoost, LightGBM, LSTM, GRU, survival analysis and calibration. The data source is the USGS ComCat catalogue. I also cite an earlier B.Tech project with the same title, because my work builds on and extends it.

**Likely examiner questions**
- *How did you check the references?* Every DOI was resolved against Crossref.
- *How is your work different from the earlier B.Tech project?* Leak-free evaluation, baselines with confidence intervals, calibration, multi-horizon/hazard forecasting and deep learning.

---

## Timing plan

`[MISSING: your time limit]`. This plan assumes **15 minutes**; scale it proportionally for a different limit.

| Section | Slides | Minutes |
|---|---|---|
| Title + outline | 1-2 | 0.75 |
| Introduction & problem | 3 | 1.0 |
| Literature survey + framework | 4-6 | 2.5 |
| Research gaps & objectives | 7 | 1.0 |
| Methodology + tools | 8-10 | 2.25 |
| Data collection, description, exploration, timeline | 11-14 | 2.5 |
| Results | 15-18 | 3.25 |
| Discussion + objectives vs progress | 19-20 | 1.25 |
| Conclusion + future scope | 21-22 | 0.75 |
| References | 23 | 0.25 (show only) |
| **Total** | 23 | **15.5** (trim slide 13 or 18 if over time) |

## Checklist: what you still need to do manually

1. Fill in `[MISSING: guide name]`, `[MISSING: department, college]`, `[MISSING: review type]` and `[MISSING: date]` on slide 1, and your real time limit (timing plan).
2. Set planned dates for the three pending tasks (slide 14) and re-run `make_charts.py` if you want them drawn.
3. Take the dashboard screenshot for slide 22. Add your key to `webapp/.google_maps_key` first, then follow the instructions on slide 22.
4. Resolve the `[VERIFY]` items:
   - dataset details for DeVries 2018, Mallouhy 2019 and Zlydenko 2023 (read the papers);
   - Scopus indexing of the two IEEE conference papers;
   - the second author of [15];
   - the LightGBM proceedings URL [18];
   - how your guide wants the prior B.Tech project [24] cited.
5. Decide with your guide how to present the overlap with the earlier B.Tech project of the same title (cited as [24]).
6. Re-run `presentation/scripts/*.py` after any pipeline re-run, then update the numbers in this file from `assets/facts.json`.

## Asset list

| File | Slide | How it was made |
|---|---|---|
| `assets/fig_magnitude_distribution.png` | 3 | chart, `make_charts.py`, from `outputs/02_processed/02_cleaned_catalog.csv` |
| `assets/fig_conceptual_framework.png` (+ `diagrams/conceptual_framework.mmd`) | 6 | diagram, `make_diagrams.py` |
| `assets/fig_pipeline.png` (+ `diagrams/pipeline.mmd`) | 8 | diagram, `make_diagrams.py` |
| `assets/fig_model_architecture.png` (+ `diagrams/model_architecture.mmd`) | 9 | diagram, `make_diagrams.py` |
| `assets/fig_split_timeline.png` | 11 | chart, from `outputs/04_models/04_split_summary.json` |
| `assets/fig_positive_rate_by_horizon.png` | 12 | chart, from `outputs/03_features/03_feature_engineering_report.json` |
| `assets/fig_active_cells_map.png` | 13 (and optional title background) | chart, from `outputs/03_features/03_active_cells.csv` + cleaned catalog |
| `assets/fig_events_per_month.png` | 13 | chart, from `outputs/02_processed/02_cleaned_catalog.csv` |
| `assets/fig_gantt.png` | 14 | chart, from git history + proposal date |
| `assets/fig_model_comparison.png` | 15 | chart, from `outputs/05_metrics/05_evaluation_metrics.json`, `05_baseline_metrics.json` |
| `assets/fig_ci_vs_etas.png` | 16 (and optional 19) | chart, from `outputs/05_metrics/05_bootstrap_ci.csv` |
| `assets/fig_calibration_effect.png` | 17 | chart, from `outputs/05_metrics/05_calibration_effect.csv` |
| `assets/fig_horizon_skill.png` | 17 | chart, from `outputs/05_metrics/05_metrics_by_horizon.csv` |
| `assets/fig_backtest.png` | 18 | chart, from `outputs/06_backtest/06_backtest_per_date.csv` |
| `assets/fig_feature_importance.png` | 18 | chart, from `outputs/04_models/04_model_lightgbm.pkl` |
| `assets/screenshot_dashboard.png` | 22 | **you take this** (see slide 22) |
| `assets/facts.json` | all | every quoted value with its source file, from `extract_facts.py` |
