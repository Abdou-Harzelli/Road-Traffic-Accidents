# T7Vr1-B6 — Road accidents in Addis Ababa (Th7, G1)

Complete documentation of the machine-learning mini-project.
Everything below was produced by the executable notebook
`notebooks/Results_export.ipynb` and stored in `data/T7Vr1-B6_results.csv`.

---

## 1. Context and assignment

| Item | Value |
|---|---|
| Theme | Th7 — Road accidents (Addis Ababa) |
| Group / pair | G1 / **T7Vr1-B6** |
| Task | **Regression** (count of casualties) |
| Model | `MLPRegressor` |
| Baseline | `DummyRegressor(strategy="mean")` |
| Question | *How many people are hurt in an accident (number of casualties) given the circumstances of the accident?* |
| Dataset | Addis Ababa City Road Traffic Accident Severity Dataset — Enyew, G.G. (2025), figshare DOI `10.6084/m9.figshare.28122899` |
| Reference split | `KFold(5)` repeated 3 times = **15 validation folds** |
| Tuned hyperparameters | `hidden_layer_sizes ∈ {(16,), (64,), (64, 32)}` × `learning_rate_init ∈ {0.001, 0.01, 0.1}` (9 combinations) |
| Fixed hyperparameters | `activation="relu"`, `solver="adam"`, `alpha=1e-4`, `batch_size=32`, `max_iter=500`, `early_stopping=True`, `random_state=42` |
| Splits to test | **Imposed:** small-data (10 % train / 90 % test), out-of-period (day → night). **Optional:** repeated 80/20 over 10 seeds. |
| Optional ablation | Remove one variable family — assigned: **without driver variables** |
| Metrics | MAE, RMSE, R², mean Poisson deviance (optional), fit/predict time |

---

## 2. Dataset

- **13,063** police-recorded accidents, **31** columns, 2016–2022.
- Almost all variables are categorical (age bands, experience bands, road type, weather, vehicle type…).
- **No exact duplicate rows**; several columns contain missing values and literal `Unknown`/`na` tokens.

### 2.1 Target: `Number_of_casualties`

| Casualties | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Accidents | 8,931 | 2,414 | 963 | 408 | 207 | 109 | 22 | 9 |

- Mean **1.55**, standard deviation **1.01**, median **1**, range **1–8**.
- Skewness **2.37** (still **1.59** after `ln(1+y)`): a small, right-skewed count.

### 2.2 Variables excluded (leakage)

The assignment forbids using anything that directly encodes the outcome:

- `Casualty_class`, `Casualty_gender`, `Age_band_of_casualty`, `Fitness_of_casuality`
- `Accident_severity`
- `Work_of_casuality` and `Pedestrian_movement` (they describe the casualty, not the accident)

### 2.3 Bias

The data are **police-recorded**: unreported accidents are missing, reporting practices may
change over time, and the file has **no year column** (the 2016–2022 period cannot be used
for a true chronological out-of-period split).

---

## 3. Hypotheses (Step 0)

- **H1 — scaling matters.** An MLP is trained by gradient descent on weighted sums; unscaled
  inputs (`Hour` 0–24, 0/1 dummies) make the loss badly conditioned. Removing
  `StandardScaler` should clearly increase MAE.
- **H2 — capacity vs learning rate.** More capacity and a larger step should first help, then
  hurt: a moderate network at `lr_init=0.001/0.01` should be near the optimum, while
  `lr_init=0.1` should be unstable.
- **H3 — `Time` as identifier.** Rows of one accident share the same `Time`, so keeping
  `Time` as a raw `HH:MM:SS` category could act as an accident identifier and inflate the
  score. The notebook tests this against a numeric `Hour`.

---

## 4. Methodology

### 4.1 Cleaning

1. Remove exact duplicates (none here) and all leakage columns (section 2.2).
2. Replace `Unknown`/`na`-like tokens by missing values (a fixed vocabulary, not learned).
3. Drop rows without a target; drop all-empty feature columns.
4. Missing values are imputed **inside the pipeline** (`median` for numeric,
   `most_frequent` for categorical), so the imputer is fitted on training folds only.
5. Rare categories (< 1 % of a training fold) are merged into `OTHER_RARE` by a small
   transformer fitted **on the training fold only**.
6. `Time` (`HH:MM:SS`) becomes a numeric **`Hour`** (0–23.98). Keeping the raw timestamp as
   a category would create more than 1,000 levels and could act as an accident identifier.

### 4.2 Encoding

- **Ordinal** (ordered bands, explicit order, `Unknown` last):
  - `Age_band_of_driver`: Under 18 → 18-30 → 31-50 → Over 51 → Unknown
  - `Driving_experience`: No Licence → Below 1yr → 1-2yr → 2-5yr → 5-10yr → Above 10yr → Unknown
  - `Service_year_of_vehicle`: Below 1yr → 1-2yr → 2-5yrs → 5-10yrs → 5-11yrs → Above 10yr → Unknown
- **One-hot** for all nominal variables (`handle_unknown="ignore"`).
- **Mixed** encoding = ordinal for the three ordered bands + one-hot for the rest
  (reference encoding). The **one-hot everywhere** variant is the comparison encoding.
- **Scaling**: `StandardScaler` on numeric and ordinal values. One-hot indicators are left
  as 0/1. Scaled vs unscaled is tested explicitly.

### 4.3 Final feature set (23 features)

| Family | Variables |
|---|---|
| Time / calendar | `Hour`, `Day_of_week` |
| Weather & light | `Weather_conditions`, `Light_conditions` |
| Road & location | `Road_surface_type`, `Road_surface_conditions`, `Road_allignment`, `Types_of_Junction`, `Lanes_or_Medians`, `Area_accident_occured` |
| Collision | `Type_of_collision`, `Cause_of_accident` |
| Driver | `Age_band_of_driver`, `Drivers_gender`, `Educational_level`, `Driving_experience`, `Vehicle_driver_relation` |
| Vehicle | `Type_of_vehicle`, `Owner_of_vehicle`, `Service_year_of_vehicle`, `Defect_of_vehicle`, `Vehicle_movement` |
| Counts | `Number_of_vehicles_involved` |

### 4.4 Reference split (defined before any learning)

- **80/20 hold-out**, `random_state=42`: **10,450 training** rows, **2,613 test** rows.
  The test set is used **once**, after all choices are frozen.
- On the training part: **`RepeatedKFold(n_splits=5, n_repeats=3)`** = 15 folds.
- The cleaned dataset is exported with a `split_ref` column (`train`/`test`) to
  `data/dataset_clean.csv`.

### 4.5 Pipeline

```
ColumnTransformer
├── num : SimpleImputer(median) → StandardScaler
├── ord : SimpleImputer(most_frequent) → OrdinalEncoder → StandardScaler
└── nom : RareCategoryMerger(1 %) → SimpleImputer(most_frequent) → OneHotEncoder
                       ↓
                 MLPRegressor
```

Because everything is inside one `Pipeline`, imputers, encoders, scalers and the rare-category
merger are re-fitted on every training fold — no preprocessing leakage.

### 4.6 Metrics

- **MAE** — average absolute error in casualties (primary, used to select the model).
- **RMSE** — penalises large errors more strongly.
- **R²** — share of variance explained; 0 = mean baseline, < 0 = worse than the mean.
- **Mean Poisson deviance** — natural for non-negative counts (optional metric).
- **Fit / predict time** — measured with `time.perf_counter()`.

---

## 5. Results

### 5.1 Baseline (reference CV, 15 folds)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| `DummyRegressor(mean)` | 0.7361 ± 0.0120 | 0.9963 | −0.0008 |
| `MLPRegressor`, default `(100,)`, `lr=0.001` | 0.6819 ± 0.0163 | 0.9645 | 0.0622 |

The default MLP already beats the constant-mean baseline by **0.054 MAE**.

### 5.2 Hyperparameter tuning (Step 6)

`GridSearchCV` on the 5×3 reference CV (9 configurations × 15 folds = 135 fits), selected by MAE.

| `hidden_layer_sizes` | `learning_rate_init` | CV MAE | CV RMSE | CV R² | fit time (s) |
|---|---:|---:|---:|---:|---:|
| **(16,)** | **0.01** | **0.6701 ± 0.0206** | **0.9610** | **0.0688** | 6.37 |
| (16,) | 0.001 | 0.6803 ± 0.0165 | 0.9632 | 0.0647 | 7.33 |
| (16,) | 0.1 | 0.7141 ± 0.0256 | 0.9842 | 0.0232 | 6.12 |
| (64,) | 0.001 | 0.6817 ± 0.0172 | 0.9640 | 0.0631 | 7.83 |
| (64,) | 0.01 | 0.6764 ± 0.0304 | 0.9676 | 0.0560 | 7.95 |
| (64,) | 0.1 | 0.7318 ± 0.0155 | 0.9957 | 0.0006 | 13.41 |
| (64, 32) | 0.001 | 0.6864 ± 0.0192 | 0.9633 | 0.0644 | 12.82 |
| (64, 32) | 0.01 | 0.6772 ± 0.0331 | 0.9692 | 0.0529 | 9.91 |
| (64, 32) | 0.1 | 0.7220 ± 0.0290 | 0.9809 | 0.0297 | 10.67 |

**Best: `hidden_layer_sizes=(16,)`, `learning_rate_init=0.01` → CV MAE 0.6701, R² 0.0688.**
Total tuning time ≈ 162 s.

What the table says:

- **Learning rate.** `0.1` is clearly the worst for every architecture (MAE jumps by
  0.04–0.05, R² falls to ≈ 0): the steps are too large, the loss overshoots and early
  stopping fires on a poor solution.
- **Capacity.** A small network `(16,)` is enough. `(64,)` and `(64,32)` do **not** improve
  validation MAE; they only increase fit time and variance. The signal in the circumstances
  is limited, so extra capacity mostly fits noise.
- **Convergence.** With `early_stopping=True`, every configuration stops after **14–19
  epochs** (far below `max_iter=500`). At `lr=0.1` the final training loss stays around
  0.50 and the internal validation R² is ≈ 0, confirming unstable optimisation.

**Target `ln(1+y)` (bonus).** The same best pipeline trained on `ln(1+y)` reaches
MAE **0.6325** but R² **0.0368** and RMSE **0.9775**. It reduces the average absolute error
by pulling predictions toward small counts, but explains less variance; it is reported as a
secondary experiment, not selected as the final model.

### 5.3 Encoding and scaling (Step 4)

Reference CV, tuned hyperparameters.

| Encoding | Scaling | MAE | RMSE | R² |
|---|---|---|---:|---:|---:|
| Mixed (ordinal + one-hot) | **on** | **0.6701** | **0.9610** | **0.0688** |
| Mixed (ordinal + one-hot) | off | 0.6819 | 0.9653 | 0.0605 |
| One-hot everywhere | on | 0.6880 | 0.9671 | 0.0571 |
| One-hot everywhere | off | 0.6823 | 0.9665 | 0.0583 |

- **Scaling helps only the mixed encoding**: mixed on = 0.6701 vs off = 0.6819 (−0.012 MAE).
  For pure one-hot the effect reverses slightly (0.6880 on vs 0.6823 off, +0.006), because
  all one-hot inputs are already 0/1 and the scaler only adds noise to the optimisation.
- **Mixed encoding is best**: giving the ordered bands a single ordered code respects their
  meaning and reduces dimensionality compared with one-hot.
- H1 is therefore **confirmed for the reference encoding**: `StandardScaler` matters when
  numeric and ordinal features are present, exactly as the sheet expects.

### 5.4 Final evaluation on the hold-out test set (Step 7)

Refit once on the 10,450 training rows, evaluated once on the 2,613 test rows.

| Model | MAE | RMSE | R² | Poisson dev. | fit (s) | predict (s) |
|---|---:|---:|---:|---:|---:|---:|
| `DummyRegressor(mean)` | 0.7702 | 1.0601 | −0.0023 | 0.5418 | n/a | n/a |
| **Tuned MLP `(16,)`, `lr=0.01`** | **0.6760** | **1.0169** | **0.0777** | **0.5171** | 2.45 | 0.03 |

The MLP reduces MAE by **0.094 casualties** (−12 %) and Poisson deviance by **0.025**,
but R² remains low (0.078). The test score is consistent with the CV score (0.069), so the
model is not overfitting the training set — it simply explains little of the variance.

### 5.5 Error analysis

Errors by true number of casualties (test set):

| True casualties | n | mean prediction | MAE | bias (true − pred) |
|---|---:|---:|---:|---:|
| 1 | 1,754 | 1.39 | 0.41 | −0.39 (over-predicts) |
| 2 | 478 | 1.53 | 0.54 | +0.47 (under-predicts) |
| 3 | 211 | 1.61 | 1.41 | +1.39 |
| 4+ | 170 | 1.81 | 2.92 | +2.92 |

- The model predicts **≈ 1.4–1.8 casualties for almost everyone**. It is well calibrated on
  the majority class (1 casualty) and systematically **under-predicts accidents with 3 or
  more casualties** (13 % of accidents have 3+; 4+ alone is 5.8 %).
- Errors are slightly larger at **night** (`Darkness – lights lit`: MAE 0.78) than in
  **daylight** (MAE 0.64), and for accidents with **4 vehicles** (MAE 1.26 vs 0.37 for
  1 vehicle).
- The 10 largest test errors are all high-casualty accidents (6–8 casualties in 9 of 10
  cases) predicted between about 1.1 and 2.4. This is the classic behaviour of a
  squared-error regressor on a skewed count: it minimises average error by staying near
  the mode.

### 5.6 Splits to test (Step 8)

Only the split changes; the pipeline and tuned hyperparameters are fixed. A `DummyRegressor`
is run next to each MLP.

| Protocol | MLP MAE | MLP R² | Dummy MAE |
|---|---:|---:|---:|
| **S1 (optional)** repeated 80/20, 10 seeds | 0.6954 ± 0.0191 | 0.0641 ± 0.0226 | 0.7542 |
| **S2 (imposed)** 10 % train / 90 % test, 10 seeds | 0.7165 ± 0.0239 | −0.0239 ± 0.0530 | 0.7497 |
| **S3 (imposed)** train day (06–18h), test night | 0.7740 | −0.1612 | 0.7946 |
| **S4 (extra)** accident-grouped `GroupKFold(5)` | 0.6838 | 0.0580 | 0.7361 |

- **S1** confirms the CV result: MAE ≈ 0.70 with a small standard deviation (±0.02), so the
  score is stable across random splits.
- **S2** (1,306 training rows) degrades MAE to 0.72 and R² becomes negative on average: the
  MLP needs data; 10 % is not enough to estimate a reliable mapping.
- **S3** is the hardest: training on daytime and testing on nighttime gives MAE 0.77 and
  **R² = −0.16**. The night distribution differs (light, behaviour, reporting), so the model
  transfers poorly. This is a distribution-shift test, not a true chronological one.
- **S4** (rows of the same accident kept in the same fold) gives 0.684, very close to the
  random CV. With the cleaned features and `Time → Hour`, there is no sign that the random
  split is inflated by accident-level duplicates.

### 5.7 Optional ablation (Step 9)

Same folds and tuned hyperparameters; one family is removed at a time.

| Experiment | MAE | ΔMAE | R² | ΔR² |
|---|---:|---:|---:|---:|
| Full features (reference) | 0.6701 | — | 0.0688 | — |
| **Without driver variables (assigned)** | 0.6750 | **+0.0049** | 0.0578 | **−0.0111** |
| Without weather and light | 0.6766 | +0.0065 | 0.0568 | −0.0121 |
| Without vehicle variables | 0.6780 | +0.0078 | 0.0626 | −0.0062 |
| Without road and location | 0.6739 | +0.0037 | 0.0564 | −0.0124 |

- Removing the **driver variables** costs **+0.005 MAE** and **−0.011 R²**: they carry a
  small but real amount of information (mainly age band and experience).
- Every family contributes slightly; none is dominant. The largest MAE increase comes from
  removing the **vehicle** family (+0.008), consistent with the error analysis (vehicle
  count is the strongest numeric signal).
- The deltas are small compared with the fold-to-fold standard deviation (≈ 0.02), so the
  ablation should be read as “no family is indispensable”, not as a strong ranking.

---

## 6. Discussion

### 6.1 Hypotheses: verdict

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1 — scaling matters** | **Confirmed for the reference encoding** | Mixed encoding: 0.6701 with scaling vs 0.6819 without. Pure one-hot is unaffected (already 0/1), and scaling it is slightly harmful. |
| **H2 — capacity / learning rate** | **Partly confirmed** | `lr=0.1` is clearly unstable (MAE +0.04–0.05, R² ≈ 0). But more capacity does **not** help: `(16,)` is the best, so the “larger is better” part is rejected. |
| **H3 — `Time` leak** | **Rejected** | Raw `Time` (with rare levels merged) gives R² 0.059 vs 0.070 for numeric `Hour`, and is much more variable (std 0.033 vs 0.018). There is no leakage once casualty-describing columns are removed and rare time levels are merged. |

### 6.2 Why is R² so low?

This is expected for this dataset and is explicitly discussed by the assignment:

1. **The target is a rare-event count.** 68 % of accidents have exactly 1 casualty and only
   5.8 % have 4 or more. A squared-error model minimises average error by predicting close
   to 1.5 for everyone; it cannot capture the rare large accidents.
2. **The inputs describe circumstances, not impact severity.** Passenger occupancy, impact
   speed, restraint use, road geometry at the exact point — the variables that really drive
   casualties — are absent.
3. **Police reporting bias.** The recorded sample is not the population of accidents.
4. **Irreducible noise.** Two accidents with identical recorded circumstances can have
   different casualty counts.

An R² of ≈ 0.07–0.08 therefore means “the circumstances contain a small but real signal”,
not “the model is broken”. The MLP clearly beats the mean baseline on MAE, RMSE and Poisson
deviance.

### 6.3 A note on earlier drafts

Some earlier results in the project (R² ≈ 0.24) came from a pipeline that kept raw `Time`
as a category together with casualty-describing columns. Those columns are now removed and
`Time` is replaced by `Hour`; the honest, reproducible score is **R² ≈ 0.07–0.08**. The
notebook and `data/T7Vr1-B6_results.csv` are the single source of truth.

### 6.4 Limits and perspectives

- **Count model.** A Poisson / negative-binomial GLM (or a log-link) is theoretically better
  suited than plain squared-error regression; it would treat rare high counts more fairly.
- **Ordinal target.** An ordinal/ordinal-classification view (1, 2, 3, 4+) could improve the
  ranking of severe accidents.
- **Better features.** Occupancy, speed, vehicle mass, seat belts, exact location, and a year
  column (for a true out-of-period split) would help.
- **Comparison with other pairs.** The same data and reference split are used by the other
  pairs of G1, each with its own assigned model (ElasticNet, KNN, SVR, Random Forest and
  polynomial Ridge). Formal comparison is done across their exported results; on this kind
  of tabular data, tree ensembles may capture the interactions better than a small MLP.

---

## 7. Reproduction

### Files

```
data/
  Addis_Ababa_city_RTA.csv     raw dataset (download from figshare)
  dataset_clean.csv            cleaned data + split_ref (train/test), written by section 3
  T7Vr1-B6_results.csv         one row per experiment (required deliverable)
  leakage_check.csv            raw Time vs numeric Hour diagnostic
notebooks/
  Results_export.ipynb         the whole study, self-contained (Run All)
docs/
  PROJECT.md                   this document
requirements.txt               pinned versions
README.md                      quick start
```

### Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# put Addis_Ababa_city_RTA.csv in data/
# open notebooks/Results_export.ipynb and Run All
```

- `FAST = True` (first code cell) is a ~2-minute smoke test; **never submit its output**.
- Full run: about 5–10 minutes on 8 cores.
- All randomness is fixed: `random_state=42` for the split, the folds, the MLP and the
  rare-category transformer; `SEEDS = 42…51` for the repeated splits.

### Output format

`data/T7Vr1-B6_results.csv` has exactly:

```
group, pair, model, experiment, config, seed, best_params, metrics,
fit_time_s, predict_time_s, tuning_time_s
```

with `experiment ∈ {baseline, tuning, scaling, split, ablation}` and `metrics` a JSON object
(`MAE`, `RMSE`, `R2`, `PoissonDev`, plus `*_std` / `d*` where relevant).

---

## 8. Notebook map

| Project step | Notebook section |
|---|---|
| 0. Hypotheses | title |
| 1. Exploration (EDA) | 1 |
| 2. Cleaning and encoding | 2 and 4 |
| 3. Reference split (before learning) | 3 |
| 4. Scaling (with / without) | 9 |
| 5. Baseline | 6 |
| 6. Hyperparameter tuning | 7 |
| 7. Final evaluation and error analysis | 8 |
| 8. Splits to test (2 imposed + 1 optional + 1 extra) | 10 |
| 9. Optional ablation | 11 |
| 10. Comparison / export | 12–13 |
| Deliverable `dataset_clean.csv` | section 3 |
| Deliverable `results.csv` | section 12 |
