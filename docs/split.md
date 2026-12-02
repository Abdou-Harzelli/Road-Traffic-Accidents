# Step 8 — Model Evaluation with Different Data Splits

## 1. Objective

The objective of this step is to evaluate the robustness, stability, and data-efficiency of the optimized `MLPRegressor` model using different data splitting strategies.

The same preprocessing pipeline and optimized hyperparameters from the previous steps are maintained. Only the training and testing splits are changed.

Three experiments are conducted.

## 2. Test 1 — Small-Data Regime (10% Training / 90% Testing)

### Objective
Evaluate the model's ability to learn from a limited amount of training data.

### Methodology
- Use 10% of the original training dataset for training (1,045 samples).
- Use the remaining 90% for testing (9,405 samples).
- Keep the same preprocessing pipeline and optimized MLP hyperparameters.
- Evaluate using MAE, RMSE, and R².

### Results

| Metric | Value |
|---|---:|
| MAE | 0.687960 |
| RMSE | 0.986248 |
| R² | 0.037335 |

### Discussion
The model's performance decreases significantly when trained with only 10% of the available data. This indicates that the MLPRegressor requires a sufficient number of training samples to learn meaningful patterns and make reliable predictions.

## 3. Test 2 — Out-of-Period Evaluation (Day vs. Night)

### Objective
Evaluate the model's ability to generalize to a different data distribution.

### Methodology
Since the dataset does not contain a year column, the alternative strategy specified in the assignment is used:
- **Training set:** Daytime accidents (7,487 samples).
- **Testing set:** Nighttime accidents (2,963 samples).

The model is trained on daytime accidents and evaluated on nighttime accidents using the same preprocessing pipeline and hyperparameters.

### Results

| Metric | Value |
|---|---:|
| MAE | 0.776373 |
| RMSE | 1.219697 |
| R² | -0.329134 |

### Discussion
The negative R² indicates that the model performs worse than a baseline predictor that always predicts the mean number of casualties in the test set.

This suggests that the model struggles to generalize from daytime to nighttime accidents, highlighting its sensitivity to changes in data distribution.

**Note:** This experiment is a day/night distribution-shift evaluation, not a true chronological out-of-period evaluation.

## 4. Test 3 — Repeated 80/20 Hold-Out (10 Seeds)

### Objective
Measure the stability and variability of the model's performance across different random train-test splits.

### Methodology
- Perform 10 independent 80/20 train-test splits using different random seeds.
- Train a new independent copy of the optimized pipeline for each split.
- Calculate MAE, RMSE, and R² for every experiment.
- Compute the mean and standard deviation of the results.

### Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| MAE | 0.558092 | 0.029042 |
| RMSE | 0.868314 | 0.043585 |
| R² | 0.267833 | 0.036932 |

### Discussion
The relatively low standard deviations indicate that the model produces reasonably consistent results across the 10 random splits. This demonstrates reasonable stability when training and testing data come from the same distribution.

## 5. Overall Conclusion

The three experiments provide complementary insights into the behavior of the optimized MLPRegressor:

- **Small-Data Regime:** Performance decreases when only 10% of the training data is available, showing the importance of data quantity.
- **Day/Night Evaluation:** The negative R² reveals difficulties in generalizing to nighttime accidents when trained only on daytime accidents.
- **Repeated 80/20 Hold-Out:** The relatively low standard deviations demonstrate reasonable stability across different random splits.

Overall, the model performs more consistently when sufficient training data is available and training and testing samples follow similar distributions. However, its generalization capability remains limited under significant distribution shifts.