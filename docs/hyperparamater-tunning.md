# Step 6 — Hyperparameter Tuning for MLPRegressor

## 1. Purpose of Step 6

The purpose of Step 6 is to optimize the internal architecture and learning dynamics of our `MLPRegressor` model while keeping the winning preprocessing strategy from Step 4 (**Configuration C: Mixed Encoding + StandardScaler**) fixed.

In neural networks, model performance depends heavily on balancing **model capacity** (how complex the learned patterns can be) and **optimization stability** (how smoothly the gradient descent optimizer converges toward a minimum loss).

In this phase, we systematically search across two assigned hyperparameters (`hidden_layer_sizes` and `learning_rate_init`) using cross-validation strictly on the training split (`split_ref == "train"`), while keeping the final test split completely untouched.

---

## 2. Hyperparameters Investigated

According to the assignment sheet (`T7Vr1-B6`), we vary two hyperparameters across 3 values each ($3 \times 3 = 9$ configurations) and hold all other parameters constant:

### Varied Hyperparameters

1. **`hidden_layer_sizes`: `{(16,), (64,), (64, 32)}`**
   - Controls the depth and width (capacity) of the neural network.
   - `(16,)` is a compact single-layer network with lower capacity and lower risk of overfitting.
   - `(64,)` increases single-layer representation capacity.
   - `(64, 32)` introduces a two-layer hierarchy capable of capturing non-linear feature interactions, at the cost of higher variance if training noise is memorized.

2. **`learning_rate_init`: `{0.001, 0.01, 0.1}`**
   - Controls the initial step size used by the Adam optimizer to update network weights.
   - `0.001` takes small, stable steps downhill.
   - `0.01` accelerates convergence on standardized tabular features.
   - `0.1` takes very large steps, which can overshoot optimal weights and trigger premature early stopping.

### Fixed Hyperparameters

| Parameter | Value | Role |
|---|---|---|
| `activation` | `'relu'` | Introduces non-linearity in hidden layers |
| `solver` | `'adam'` | Adaptive gradient-based weight optimizer |
| `alpha` | `1e-4` | L2 regularization penalty to control weight magnitudes |
| `batch_size` | `32` | Mini-batch size per gradient update |
| `max_iter` | `500` | Maximum training epochs allowed |
| `early_stopping` | `True` | Halts training when internal validation score stops improving |
| `random_state` | `42` | Ensures reproducible weight initialization and shuffling |

---

## 3. Cell-by-Cell Explanation

### Cell 1 — Imports & Seed Setup

#### Purpose
Import the required libraries for pipelines, preprocessing, neural network regression, cross-validation grid search, timing, and visualization.

#### What we do
We import `GridSearchCV`, `RepeatedKFold`, `Pipeline`, `ColumnTransformer`, `MLPRegressor`, `time`, `matplotlib`, and `seaborn`, and fix `RANDOM_STATE = 42`.

#### Why?
Fixing the random seed guarantees that cross-validation splits and neural network weight initializations remain reproducible across runs.

---

### Cell 2 — Load Data & Verify Feature Groups

#### Purpose
Load the cleaned dataset and partition the training features into numeric, ordinal, and nominal groups.

#### What we do
We load `dataset_clean.csv`, select rows where `split_ref == "train"`, separate `X_train` and `y_train` (`Number_of_casualties`), and verify the ordered categories for `Age_band_of_driver`, `Driving_experience`, and `Service_year_of_vehicle`.

#### Why?
Only `split_ref == "train"` may be used during hyperparameter selection so that the test set remains an unbiased final benchmark.

---

### Cell 3 — Build the Winning Pipeline (Mixed Encoding + Scaling)

#### Purpose
Construct the end-to-end preprocessing and modeling pipeline selected from Step 4.

#### What we do
We combine three preprocessing branches inside a `ColumnTransformer`:
1. **Numeric (`Number_of_vehicles_involved`):** Median imputation + `StandardScaler`.
2. **Ordinal (`Age_band_of_driver`, `Driving_experience`, `Service_year_of_vehicle`):** Most-frequent imputation + `OrdinalEncoder` + `StandardScaler`.
3. **Nominal (remaining categorical features):** Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.

We attach `MLPRegressor` with all fixed hyperparameters locked in.

#### Why?
Wrapping preprocessing and the estimator inside a single `Pipeline` ensures that imputers, encoders, and scalers are fitted independently inside each CV training fold, preventing data leakage.

---

### Cell 4 — Define Hyperparameter Grid & Run `GridSearchCV`

#### Purpose
Evaluate all 9 hyperparameter combinations using Repeated K-Fold cross-validation.

#### What we do
We run `GridSearchCV` with `RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)` (15 folds $\times$ 9 combinations = 135 fits), tracking `MAE`, `RMSE`, and `R²` for both training and validation folds, and refitting the best configuration based on lowest validation `MAE`.

#### Why?
Evaluating across 15 repeated folds reduces split sensitivity and provides both mean performance and standard deviation across folds.

---

### Cell 5 — Summarize All 9 Combinations

#### Purpose
Compile the cross-validation results into a ranked comparison table.

#### What we do
We extract `mean_test_MAE`, `std_test_MAE`, `mean_train_MAE`, `mean_test_RMSE`, `mean_test_R2`, and `mean_fit_time` from `search.cv_results_` and sort configurations by validation `MAE` rank.

#### Why?
Comparing training error (`Train_MAE_Mean`) against validation error (`Val_MAE_Mean`) reveals whether higher-capacity architectures underfit or overfit the training data.

---

### Cell 6 — Check MLP Convergence Across Configurations

#### Purpose
Verify how each hyperparameter configuration converged during training.

#### What we do
We fit each of the 9 `(hidden_layer_sizes, learning_rate_init)` pairs on `X_train` and inspect `n_iter_` (epochs executed before stopping), `max_iter`, `loss_`, and `best_validation_score_`.

#### Why?
Because `early_stopping=True` is enabled, checking `n_iter_` and final loss confirms whether large learning rates (`0.1`) caused unstable updates or premature termination.

---

### Cell 7 — Plot Hyperparameter Heatmaps (MAE & R²)

#### Purpose
Visualize validation performance across the 2D hyperparameter grid.

#### What we do
We generate side-by-side heatmaps showing mean validation `MAE` and mean validation `R²` across `hidden_layer_sizes` and `learning_rate_init`.

#### Why?
Heatmaps highlight optimal regions and sensitivity trends across both hyperparameters simultaneously.

---

### Cell 8 — Validation Curve (Train vs. Validation MAE)

#### Purpose
Analyze the bias-variance trade-off across learning rates and network architectures.

#### What we do
We plot both `Train_MAE_Mean` (dashed curves) and `Val_MAE_Mean` (solid curves) against `learning_rate_init` for each architecture (`(16,)`, `(64,)`, `(64, 32)`).

#### Why?
This plot visually demonstrates the generalization gap between training and validation folds, showing how `learning_rate_init = 0.01` achieves the lowest validation error while `0.1` degrades both training and validation accuracy.

---

### Cell 9 — Bonus Check: `ln(1 + y)` Target Transformation

#### Purpose
Test whether log-transforming the skewed count target improves regression metrics.

#### What we do
Using `TransformedTargetRegressor` with `np.log1p` and `np.expm1`, we train the best tuned `MLPRegressor` pipeline to predict $\ln(1 + y)$ and transform predictions back to the original casualty count scale for 15-fold CV evaluation.

#### Why?
Because `Number_of_casualties` is a right-skewed count variable, testing $\ln(1 + y)$ checks whether compressing extreme casualty counts reduces outlier sensitivity.