# NFL Fourth-Quarter Win Probability

This project predicts the home team's probability of winning an NFL game at any point in the fourth quarter. It covers the full workflow from data collection and preprocessing through exploratory analysis, model training, hyperparameter tuning, probability calibration, evaluation, and a browser-based demonstration.

Repository: https://github.com/tteothegod/ECS171_Group20_Project

## Project Team

- Matteo Godinez
- Rayan Narayanaswamy
- Amaan Pathan

## Repository Contents

| File or directory | Purpose |
|---|---|
| `PreProcess_EDA.ipynb` | Downloads or loads NFL play-by-play data, cleans it, engineers features, generates the cleaned CSV, and performs exploratory data analysis. |
| `TrainedModels.ipynb` | Creates game-separated train, calibration, and test splits; tunes and trains the four base models; and writes `model_outputs.joblib`. |
| `Calibration.ipynb` | Applies Platt scaling and isotonic regression, evaluates calibration and discrimination, and generates summary tables and figures. |
| `nfl_q4_cleaned.csv` | Preprocessed fourth-quarter plays used for model training and evaluation. |
| `pbp_2018_2023_q4.parquet` | Cached fourth-quarter NFL play-by-play data. |
| `model_outputs.joblib` | Trained model results, probability predictions, split data, feature names, and game-group identifiers. |
| `results/plots/` | Generated EDA and calibration plots. |
| `results/tables/` | Generated machine-readable CSV and JSON results. |
| `index.html` | Static browser demo of the sigmoid-kernel SVM with optional Platt calibration. |

## Data

The project uses regular-season NFL play-by-play data from 2018 through 2023 obtained through [`nfl_data_py`](https://github.com/nflverse/nfl_data_py).

The preprocessing notebook filters to fourth-quarter plays and removes:

- Tied-game results
- Plays with missing `down` values
- Plays with missing values in a model feature, target label, or game identifier

The target variable is `home_win`, equal to `1` when the home team wins and `0` when the away team wins.

To keep features in the home-team reference frame, possession, field position, timeouts, downs, and yardage are transformed relative to the home team. Missing betting spreads are imputed with `0`.

## Features

The final models use 11 features:

1. `home_score_diff`
2. `quarter_seconds_remaining`
3. `home_clock_advantage`
4. `home_has_possession`
5. `home_field_position`
6. `home_down_adv`
7. `home_ydstogo_adv`
8. `home_timeouts`
9. `away_timeouts`
10. `spread_line`
11. `score_time_ratio`

## Models and Evaluation

The project trains and compares:

- Logistic Regression
- Random Forest
- XGBoost
- Support Vector Machine

All splitting is grouped by `game_id` so that plays from the same game cannot appear in more than one split or training fold. The data is divided into:

- 60% training
- 20% calibration
- 20% test

Hyperparameters are selected with randomized search and 5-fold `GroupKFold` cross-validation, using negative log-loss as the primary search metric.

The calibration notebook evaluates uncalibrated probabilities and two calibration methods:

- Platt scaling
- Isotonic regression

Reported metrics include log-loss, Brier/MSE score, expected calibration error, ROC-AUC, and accuracy. The notebook also produces reliability diagrams, calibration learning curves, bootstrap confidence intervals, late-game error analysis, and score-time-ratio diagnostics.

## Setup

Python 3 with Jupyter Notebook or JupyterLab is required.

From the repository root, create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter pandas numpy scipy matplotlib seaborn \
  scikit-learn xgboost joblib nfl_data_py pyarrow
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

The repository includes cached data and trained artifacts, so the full data download and model search are not required to view or rerun every analysis.

## Reproducing the Analysis

Run the notebooks in this order:

1. Open `PreProcess_EDA.ipynb`.
   - If `pbp_2018_2023_q4.parquet` is missing, the notebook downloads the 2018--2023 data and creates the cache.
   - Run all cells to reproduce `nfl_q4_cleaned.csv`, EDA results, and `results/plots/q4_eda_emp_wp_hist.png`.

2. Open `TrainedModels.ipynb`.
   - Run all cells to read the cleaned CSV, perform grouped splits and hyperparameter tuning, and write `model_outputs.joblib`.
   - Randomized searches use 25 iterations for the base models and may take time on slower machines.

3. Open `Calibration.ipynb`.
   - Run all cells to load `model_outputs.joblib`, fit the calibrators, and generate the calibration tables in `results/tables/` and plots in `results/plots/`.

## Running the Web Demo

The demo in `index.html` contains a self-contained implementation of the sigmoid-kernel SVM and runs entirely in the browser. It lets you switch between the uncalibrated model and Platt-calibrated probabilities.

Start a local HTTP server from the repository root:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000/index.html.

Enter a score differential, fourth-quarter time remaining, spread, possession, field position, down and distance, and timeout values to calculate a home-win probability.

The demo can also be opened directly as a local HTML file, although an HTTP server is recommended.

## Key Generated Outputs

- `results/tables/calibration_summary.csv`: test-set metrics for uncalibrated, Platt-scaled, and isotonic models
- `results/tables/calibration_by_time.csv`: calibration metrics in fourth-quarter time buckets
- `results/tables/bootstrap_deltas.csv`: bootstrap calibration improvements and confidence intervals
- `results/tables/isotonic_diagnostics.csv`: isotonic calibration learning and boundary diagnostics
- `results/tables/late_game_errors.csv`: model errors by late-game situation
- `results/tables/platt_tails.csv`: Platt-scaling behavior at probability tails
- `results/tables/dashboard_scenarios.csv`: example scenario predictions
- `results/plots/reliability_diagrams.png`: reliability diagrams and probability histograms
- `results/plots/calibration_learning_curves.png`: calibration performance as calibration-set size grows
