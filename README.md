# Beyond the day-ahead forecast: Identifying the peak hour on the Polish transmission grid

Code for the MSc thesis *Beyond the day-ahead forecast: Identifying the peak hour on the Polish
transmission grid* (Data Science & Society, Tilburg University, 2026).

The thesis asks whether Random Forest (RF), InceptionTime (IT) and a Time Series Transformer (TST)
identify the next day's peak hour more often than a baseline that selects the hour with the
highest value in the operator's day-ahead load forecast. Each model is trained twice: on all four
seasons (in-distribution, ID) and without the test season (cross-season, CS). Both versions are
evaluated on the same test days in seasonal year 2023 by top-1 accuracy.

This repository contains the full pipeline, from the three source files to the tables and figures
of the results. Data, model inputs, results and figures are not part of the repository.

## Repository structure

| Path | Content | Thesis |
|---|---|---|
| `preprocess/` | Builds the hourly dataset, the features, the chronological split and the scaled model inputs. | Sections 4.2, 4.3, 4.5, 4.7.1 |
| `eda/` | Figures of the exploratory data analysis. | Section 4.4, Appendix A |
| `models/` | Tuning, refit plan, refit and grouped permutation importance. | Sections 4.6, 4.7.2, 4.7.4 |
| `evaluation/` | Validation and test tables, statistical tests and figures. | Section 4.7.3, Chapter 5, Appendices D and E |
| `paths.py` | Data loader, colours and figure style used by `eda/` and `evaluation/`. | |
| `requirements-rf-tst.txt` | Packages for Random Forest and the Transformer. | Appendix F |
| `requirements-inceptiontime.txt` | Packages for InceptionTime, preprocessing, EDA and evaluation. | Appendix F |

The scripts write to these folders, which are ignored by git:

| Folder | Content |
|---|---|
| `data/models/` | Output of `preprocess/`. |
| `results/` | Output of `models/`, one subfolder per model, setup, scaling variant, seed and weighting option. |
| `results/evaluation/` | Tables (CSV) and figures (PNG) written by `evaluation/`. |
| `figuren/` | Figures saved with `saveFigure` in `paths.py` (PNG and PDF). |

## Data

The data are not redistributed here. They are publicly available from the two providers below and
remain subject to each provider's terms of use.

| File in `data/merged/` | Source | Content |
|---|---|---|
| `load_actual.parquet` | ENTSO-E Transparency Platform, *Total Load – Day Ahead / Actual*, Poland | Actual total load (MW) |
| `load_forecast.parquet` | ENTSO-E Transparency Platform, *Total Load – Day Ahead / Actual*, Poland | Day-ahead total load forecast (MW) |
| `era5_poland_hourly_gadm.parquet` | ERA5 hourly data on single levels, Copernicus Climate Data Store | 2 m air temperature and 2 m dew-point temperature (°C), hourly, averaged over Poland |

References:

- European Network of Transmission System Operators for Electricity. (n.d.). *Total load –
  day-ahead/actual* [Data set]. ENTSO-E Transparency Platform.
  https://transparency.entsoe.eu/load/total/dayAhead
- Hersbach, H., Bell, B., Berrisford, P., et al. (2020). The ERA5 global reanalysis. *Quarterly
  Journal of the Royal Meteorological Society, 146*(730), 1999–2049.
  https://doi.org/10.1002/qj.3803
- Copernicus Climate Change Service. *ERA5 hourly data on single levels from 1940 to present*
  [Data set]. Climate Data Store. https://doi.org/10.24381/cds.adbb2d47

The pipeline starts from these three files
Create the folder `data/merged/` and place the files there before the first
run. The scripts expect this layout:

| File | Index | Columns used |
|---|---|---|
| `load_actual.parquet` | Timezone-aware timestamps | `Actual Load` |
| `load_forecast.parquet` | Timezone-aware timestamps | `Forecasted Load` |
| `era5_poland_hourly_gadm.parquet` | `valid_time`, hourly timestamps in UTC without timezone | `temperature_c`, `dewpoint_c` |

The files must cover at least 1 December 2015 to 30 November 2023.

## Dependencies

Python 3.12.2 was used throughout. Two virtual environments were used, because the Transformer
(PyTorch, tsai) and InceptionTime (TensorFlow, aeon) need different package versions. The pinned
versions are those of Appendix F of the thesis.

```
python -m venv .venv-rf-tst
source .venv-rf-tst/bin/activate
pip install -r requirements-rf-tst.txt
```

```
python -m venv .venv-inceptiontime
source .venv-inceptiontime/bin/activate
pip install -r requirements-inceptiontime.txt
```

| Environment | Run with it | Main packages |
|---|---|---|
| `requirements-rf-tst.txt` | `models/*random_forest.py`, `models/*transformer.py` | scikit-learn 1.7.2, PyTorch 2.15.0, fastai 2.8.12, tsai 1.0.1 |
| `requirements-inceptiontime.txt` | `models/*inception_time.py`, `models/refit_plan.py`, `preprocess/`, `eda/`, `evaluation/` | scikit-learn 1.8.0, TensorFlow 2.18.1, Keras 3.15.1, aeon 1.6.0, statsmodels 0.15.0 |

The figures use the Garamond typeface. The scripts in `eda/` and the figure code in `evaluation/`
stop with an error when Garamond is not installed. Install the font, or change `font.family` in
`setPlotStyle` in `paths.py`.

## Reproducing the experiments

Run every script from the repository folder, in the order below. The scripts in `eda/` and
`evaluation/` import `paths.py`, so they need `PYTHONPATH=.`.

**1. Preprocessing.** Builds the dataset of 2,922 days, the features, the split with the 26-day
buffer and the four scaling variants.

```
python preprocess/preprocess_01_build_dataset.py
python preprocess/preprocess_02_data_quality.py
python preprocess/preprocess_03_features.py
python preprocess/preprocess_04_split.py
python preprocess/preprocess_05_scaling.py
```

**2. Exploratory data analysis.**

```
PYTHONPATH=. python eda/eda.py
PYTHONPATH=. python eda/eda_main_figures.py
PYTHONPATH=. python eda/eda_preprocessing_plots.py
```

**3. Tuning.** Models are trained on seasonal years 2016–2021 and validated on 2022. Each script
draws five configurations from its search space and fits each of them with seeds 42, 555, 666, 777
and 888, for the five training setups (ID and four CS setups), the four scaling variants, and with
and without balanced class weights.

```
python models/tune_random_forest.py
python models/tune_transformer.py
python models/tune_inception_time.py
```

**4. Refit and permutation importance.** `refit_plan.py` reads the tuning results and stores the
selected configuration and number of epochs per model and setup. The refit scripts train on the
eligible days of 2016–2022 with instance normalization and without class weights, predict the 2023
test days and compute the grouped permutation importance on those days.

```
python models/refit_plan.py
python models/refit_random_forest.py
python models/refit_transformer.py
python models/refit_inception_time.py
```

**5. Evaluation.** `results_figures.py` reads the tables written by `results_test.py`.

```
PYTHONPATH=. python evaluation/results_class_weights.py
PYTHONPATH=. python evaluation/results_validation.py
PYTHONPATH=. python evaluation/results_test.py
PYTHONPATH=. python evaluation/results_figures.py
```

Notes on running:

- Tuning is the expensive step: 1,000 fits per model, and each InceptionTime fit trains five
  networks. The other steps are short by comparison.
- A model script does not overwrite earlier work. It stops when the results folder of the run it
  is about to start already exists. Remove that folder to repeat the run.
- `evaluation/` reads only files written by `models/` and `preprocess/`, so the tables and figures
  can be rebuilt without refitting.

## Where the thesis results come from

| Thesis | Script | Output |
|---|---|---|
| Figures 2–6, A.1–A.5 | `eda/` | `figuren/` |
| Table B.4 (split sizes) | `preprocess/preprocess_04_split.py` | `data/models/*_split_tune_five_seeds.parquet`, `*_split_refit_five_seeds.parquet` |
| Table 3 | `evaluation/results_validation.py` | `results/evaluation/validation_scaling_*.csv`. The CS rows and the mean row average these values over the setups. |
| Tables E.1 and E.2 | `evaluation/results_validation.py` | `results/evaluation/validation_winners_*.csv` (selected configuration, training and validation top-1 accuracy) |
| Tables D.1–D.3 | `evaluation/results_class_weights.py` | `results/evaluation/validation_class_weights*.csv` |
| Table 4, Table E.3 (test), Figures 8–12, E.1–E.12 | `evaluation/results_test.py`, `evaluation/results_figures.py` | `results/evaluation/sq1_*.csv`, `sq2_*.csv`, `figuren/` |
| Table E.4 | `evaluation/results_test.py` | `results/evaluation/sq1_table_id_vs_tso.csv`, `sq2_table_cs_vs_tso.csv`, `sq2_table_cs_vs_id.csv` |
| Table E.6, Figure 10 | `evaluation/results_test.py` | `results/evaluation/sq3_*.csv` |
| Table E.5, Figure 13 | `evaluation/results_test.py` | `results/evaluation/sq4_table_scores.csv` and `sq4_table_differences.csv`. Figure 13 plots the values of the second file. |

Figures 1, 7, B.1 and B.2 are diagrams drawn in Draw.io and have no code.

## Reproducibility

All random steps are seeded: the draw of the configurations (seed 42), the five model seeds, the
permutations and the bootstrap. Preprocessing and evaluation are deterministic and reproduce the
reported numbers exactly from the same source files. Model fits can differ slightly between
machines and operating systems, also with identical code, data, seeds and package versions,
because of differences in numerical libraries and hardware. Such differences can move individual
predictions and therefore the accuracies in the last decimals.

## Licence

The code is released under the MIT License, see [LICENSE](LICENSE). The licence covers the code in
this repository only. The data remain subject to the terms of ENTSO-E and the Copernicus Climate
Change Service.

## Citation

de Graaff, W. V. H. (2026). *Beyond the day-ahead forecast: Identifying the peak hour on the
Polish transmission grid* [Computer software]. GitHub.
