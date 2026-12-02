# Step 7 — Final Evaluation and Error Analysis (`T7Vr1-B6`)

## 1. Purpose of Step 7

The purpose of Step 7 is to refit our best-performing model from hyperparameter tuning (`hidden_layer_sizes=(64, 32)`, `learning_rate_init=0.01`, with Configuration C: Mixed Encoding + `StandardScaler` and fixed `MLPRegressor` settings) on the full training split (`split_ref == "train"`) and evaluate it **once** on the held-out test split (`split_ref == "test"`), alongside the `DummyRegressor (mean)` baseline and a residual/error analysis.

---

## 2. Final Test Set Evaluation

| Model | Test MAE | Test RMSE | Test R² | Test Poisson Deviance | Fit Time (s) | Predict Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `DummyRegressor (mean)` | 0.770200 | 1.060075 | -0.002310 | 0.541775 | 0.001884 | 0.000181 |
| `Tuned MLP (64, 32), lr=0.01` | 0.533897 | 0.870804 | 0.323654 | 0.368392 | 19.169195 | 0.035694 |

### Key Takeaways from Final Test Metrics
- **MAE:** Drops from `0.770200` (baseline) to `0.533897` (tuned MLP), an improvement of **0.236303** casualties (**30.68%** lower average absolute error). On unseen test accidents, predictions miss the true casualty count by roughly **0.53 casualties** on average.
- **RMSE:** Improves from `1.060075` to `0.870804` (**17.85%** reduction), showing lower large-error penalty than the constant-mean baseline.
- **R²:** Reaches `0.323654` on the test set (compared to `-0.002310` for the mean baseline), capturing meaningful variance while remaining moderate due to the inherently noisy, skewed nature of small casualty counts.
- **Mean Poisson Deviance:** Improves from `0.541775` to `0.368392` (**32.00%** reduction), confirming better count-scale fit on non-negative casualty counts.
- **Runtime:** Fitting the tuned pipeline once takes ~`19.17 s`, while inference on the test set takes ~`0.036 s`.

---

## 3. Cell-by-Cell Explanation

### Cell 10 — Final Refit & One-Time Test Set Evaluation

#### Purpose
Evaluate the baseline and the tuned `MLPRegressor` pipeline once on `X_test, y_test` and measure execution times.

#### What we do
We separate `X_test` and `y_test` (`split_ref == "test"`), build the pipeline with `hidden_layer_sizes=(64, 32)` and `learning_rate_init=0.01` (keeping all fixed MLP parameters unchanged), fit both `DummyRegressor(strategy="mean")` and the tuned MLP on `X_train, y_train`, time `fit` and `predict` with `time.perf_counter()`, and compute `MAE`, `RMSE`, `R²`, and `mean_poisson_deviance` (clipping positive predictions slightly only where required by Poisson deviance).

#### Why?
The test set must only be evaluated after model and hyperparameter choices are finalized so test metrics reflect unbiased generalization performance.

---

### Cell 11 — Residual Computation & Overall Error Distribution

#### Purpose
Compute prediction residuals ($e_i = y_{\text{true}, i} - y_{\text{pred}, i}$) and absolute errors ($|e_i|$) on the test set and visualize error patterns.

#### What we do
We store `y_true`, `y_pred`, `residual`, and `abs_error` for each test row and plot (1) jittered actual vs. predicted casualties against the ideal diagonal and (2) a histogram of residuals around zero.

#### Why?
Signed residuals show *direction* of error—positive values indicate under-prediction (fewer predicted casualties than actually occurred), and negative values indicate over-prediction.

---

### Cell 12 — Error Analysis by Accident Group & Hardest Cases

#### Purpose
Identify which casualty counts and accident circumstances produce the largest errors.

#### What we do
We group test errors by casualty count buckets (`1`, `2`, `3`, `4+`) and accident attributes (such as `Number_of_vehicles_involved`, `Type_of_collision`, `Light_conditions`, and `Age_band_of_driver`), and inspect the top 10 accidents with the largest absolute errors.

#### Why?
Aggregating errors across subgroups and inspecting extreme misses clarifies model limitations for the error analysis and discussion sections.

---

## 4. Which Cases Are Hard, and Why?

- **Hardest cases:** Accidents with **higher casualty counts (`5` to `8` casualties in the top 10 errors)** are the hardest to predict. Across the top 10 errors, actual casualties average `6.10` while predicted casualties average `1.54` (mean residual `+4.56`, ranging from `+3.98` to `+6.34`).
- **Why they are hard:**
  1. **Class/count skew:** Most recorded accidents involve low casualty counts (typically 1–2), so regression models trained on overall error tend to predict closer to typical low-to-moderate values rather than rare high-casualty events.
  2. **Unobserved physical and occupancy variables:** Police-recorded circumstantial variables (time, lighting, road conditions, vehicle count, driver age band) do not capture vehicle passenger capacity/occupancy, impact velocity, or restraint use—factors that strongly influence how many people are hurt in a crash.