# Step 5 – Baseline and Model Evaluation

## 1. Objective

The objective of this step is to compare a simple baseline model with the assigned machine learning model, MLPRegressor, to determine whether the latter provides better predictions.

## 2. Baseline Model: DummyRegressor

A `DummyRegressor` with the `mean` strategy was used as the baseline.

This model always predicts the average number of casualties from its training data, without considering the accident characteristics.

It was evaluated using 5-fold cross-validation repeated 3 times, resulting in 15 validation runs.

**Baseline results:**

| Metric | Mean | Standard deviation |
|---|---:|---:|
| MAE | 0.736052 | 0.012011 |
| RMSE | 0.996344 | 0.029155 |
| R² | -0.000780 | 0.001041 |
| Training time (s) | 0.002492 | 0.006499 |
| Prediction time (s) | 0.000062 | 0.000012 |

## 3. Assigned Model: MLPRegressor

The assigned model, `MLPRegressor`, was trained using the following configuration:

| Parameter | Value |
|---|---|
| Activation | ReLU |
| Solver | Adam |
| Alpha | 0.0001 |
| Batch size | 32 |
| Maximum iterations | 500 |
| Early stopping | True |
| Random state | 42 |

Numerical features were standardized, and categorical features were encoded using One-Hot Encoding. Missing values were also handled through preprocessing.

The preprocessing and model training were performed separately within each cross-validation fold to avoid data leakage.

The same 5-fold cross-validation repeated 3 times was used, giving 15 validation runs.

**MLPRegressor results:**

| Metric | Mean | Standard deviation |
|---|---:|---:|
| MAE | 0.620954 | 0.017642 |
| RMSE | 0.869723 | 0.030487 |
| R² | 0.237198 | 0.028104 |
| Training time (s) | 30.521470 | 3.863482 |
| Prediction time (s) | 0.083900 | 0.009687 |

## 4. Results Comparison

| Metric | DummyRegressor | MLPRegressor |
|---|---:|---:|
| MAE | 0.736052 | 0.620954 |
| RMSE | 0.996344 | 0.869723 |
| R² | -0.000780 | 0.237198 |

The MLPRegressor achieved lower MAE and RMSE values and a higher R² score than the baseline. This indicates that it predicts the number of casualties more accurately.

However, the MLPRegressor requires significantly more training and prediction time than the DummyRegressor.

## 5. Conclusion

The MLPRegressor performed better than the DummyRegressor across all three regression metrics. Its results show that accident characteristics contain useful information for predicting the number of casualties.

However, the model has a higher computational cost. The results of this step establish a baseline and provide an initial evaluation of the assigned model. The reserved test set will be used for final evaluation.