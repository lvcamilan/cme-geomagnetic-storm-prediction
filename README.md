# Geomagnetic storm prediction from CME events (ML2 project)

This project predicts which coronal mass ejections (CMEs) will be linked to a geomagnetic storm at Earth (`target_gst`). The data is `cme_events_2year.csv`, derived from NASA DONKI: 2,851 CMEs from July 2023 to July 2025, of which 45 are positive (`62.36:1`).

The full write-up is in the report. This README covers the method, the main results and how to run the code.

## Method

- **Target and split:** `target_gst` is built from `linked_events`, which is never used as a feature. The ready-made column `potentially_geoeffective` is not used, because it is just `speed > 800` and not a storm outcome. Data is sorted by `start_time` and split chronologically 80/20 (`n = 2,280` train, `n = 571` test, `10` positive test cases). Identical timestamps stay on the same side of the split.
- **Preprocessing and imbalance:** The imputer, the scaler and the class weights (`class_weight`, `scale_pos_weight`, weighted `BCEWithLogitsLoss`) are fitted on training data only. The neural network stops early on the last 15% of the training period.
- **Evaluation:** The main metric is PR-AUC, compared with a random baseline of `0.018`. Precision, recall, F1 and confusion matrices are reported for the minority class.
- **Models:** `LogisticRegression`, `RandomForestClassifier`, `XGBClassifier`, a PyTorch `TorchMLP`, and an unweighted soft-voting ensemble of the last three.
- **Features:** `BASE_FEATURES` (`speed`, `half_angle`, `latitude`, `longitude`) are compared with a set that adds `earth_alignment_angle`, `prev_24h_cme_count` and `prev_24h_max_speed`. The 24-hour windows use `closed="left"`, so they contain only earlier CMEs.
- **Interpretation:** Native XGBoost importance, and permutation importance on test PR-AUC with 20 repeats.

## Results of the main pipeline (test set, `n = 571`, `10` positives)

| Model | PR-AUC (4 feat.) | PR-AUC (7 feat.) | Delta | Precision (class 1, 4 feat.) | Recall (class 1, 4 feat.) | F1 (class 1, 4 feat.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg (baseline) | `0.183` | `0.307` | `+0.124` | `0.082` | `0.400` | `0.136` |
| RandomForest | `0.203` | `0.261` | `+0.058` | `0.167` | `0.100` | `0.125` |
| XGBoost | `0.343` | `0.305` | `-0.038` | `0.500` | `0.300` | `0.375` |
| NeuralNet (`TorchMLP`) | `0.194` | `0.256` | `+0.061` | `0.238` | `0.500` | `0.323` |
| Soft-voting ensemble | `0.284` | `0.269` | `-0.014` | `0.333` | `0.300` | `0.316` |

XGBoost has the highest PR-AUC and the neural network the highest recall. The extra features clearly help only logistic regression; for the other models the 95% interval of the change includes zero. The direction and width of the CME matter most in the permutation importance.

## What the robustness checks found

`robustness_checks.py` reuses the models from the main script and tests how far these results hold.

- The 10 positive test CMEs come from only 3 storms. The 95% interval for XGBoost is `0.14` to `0.65`, so the ranking of the models is uncertain.
- All 567 CMEs measured in the plane of the sky have `longitude = 0`, which means "unknown". The models read it as "aimed at Earth".
- With those longitudes set to missing, plus a flag and `earth_alignment_angle`, test PR-AUC rises for every model:

| Model | Original (4 feat.) | Corrected |
| :--- | :---: | :---: |
| LogReg | `0.183` | `0.421` |
| RandomForest | `0.203` | `0.443` |
| XGBoost | `0.343` | `0.485` |
| NeuralNet | `0.194` | `0.535` |
| Soft-voting ensemble | `0.284` | `0.539` |

- An untrained rule (half-width minus angle from Earth, with plane-of-sky CMEs ranked last) scores `0.581` on the same test set. Machine learning is not shown to beat it.

## Project structure

```text
.
├── ml2_space_weather.py    # Training, evaluation, feature comparison, importance, horizons
├── robustness_checks.py    # Storm counts, bootstrap, expanding-window validation, longitude fix
├── cme_events_2year.csv    # Dataset (derived from NASA DONKI)
├── report.pdf              # Full write-up
└── README.md
```

## Setup and usage

The reported results were produced with Python 3.14.4 on macOS. Other versions or platforms can change the tree-based scores slightly.

1. Install the dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn==1.8.0 xgboost==3.4.1 torch==2.15.0
   ```
2. Set `DATA_PATH` in `ml2_space_weather.py` to the location of `cme_events_2year.csv`.
3. Run the main pipeline. It opens a plot window; close it to let the script finish.
   ```bash
   python ml2_space_weather.py
   ```
4. Run the robustness checks from the same folder. They take a few minutes.
   ```bash
   python robustness_checks.py path/to/cme_events_2year.csv
   ```

The two scripts print different numbers for the 1 to 7 day horizons. `robustness_checks.py` first removes rows whose label window crosses into the test period or runs past the end of the data, and the report uses those values.
