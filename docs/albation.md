# Step 9 – Optional Ablation Study

## 1. Objective

The objective of the ablation study is to evaluate the contribution of different groups of input features to the predictive performance of the MLPRegressor.

Four experiments were performed. In each experiment, one feature family was removed while keeping the same reference split, cross-validation protocol and MLP hyperparameters.

The original MLPRegressor results were used as the reference for comparison.

## 2. Experimental Setup

The four feature families removed were:

1. Weather and light: `Weather_conditions`, `Light_conditions`.
2. Driver: `Age_band_of_driver`, `Drivers_gender`, `Educational_level`, `Driving_experience`.
3. Vehicle: `Type_of_vehicle`, `Owner_of_vehicle`, `Service_year_of_vehicle`, `Defect_of_vehicle`, `Vehicle_movement`.
4. Road and location: `Road_surface_type`, `Road_surface_conditions`, `Road_allignment`, `Types_of_Junction`, `Lanes_or_Medians`, `Area_accident_occured`.

Each experiment used the same 5-fold cross-validation repeated 3 times, resulting in 15 validation runs.

The MLPRegressor configuration remained unchanged across all experiments.

## 3. Results

| Experiment | MAE | RMSE | R² |
|---|---:|---:|---:|
| Original MLP | 0.620954 | 0.869723 | 0.237198 |
| Without weather and light | 0.625258 | 0.880177 | 0.218404 |
| Without driver | 0.604192 | 0.851921 | 0.267839 |
| Without vehicle | 0.596918 | 0.843825 | 0.281747 |
| Without road and location | 0.608476 | 0.867585 | 0.240935 |

## 4. Comparison Using Delta Metrics

The change in performance was calculated by subtracting the original model's metrics from the corresponding ablation results.

\[
\Delta Metric = Metric_{ablation} - Metric_{original}
\]

| Experiment | ΔMAE | ΔRMSE | ΔR² |
|---|---:|---:|---:|
| Without weather and light | +0.004304 | +0.010454 | -0.018794 |
| Without driver | -0.016762 | -0.017802 | +0.030641 |
| Without vehicle | -0.024036 | -0.025898 | +0.044549 |
| Without road and location | -0.012478 | -0.002138 | +0.003737 |

For MAE and RMSE, negative changes indicate improvement. For R², positive changes indicate improvement.

## 5. Interpretation

Removing weather and light variables slightly decreased model performance, suggesting that these features provide useful information for predicting the number of casualties.

Removing driver variables improved all three evaluation metrics.

The largest improvement was observed when vehicle variables were removed. The MAE decreased from 0.620954 to 0.596918, while R² increased from 0.237198 to 0.281747.

Removing road and location variables also produced a small improvement in predictive performance.

These results indicate that the contribution of feature families varies. Some groups appear useful to the model, while removing others improves its validation performance.

However, the results do not establish that the removed variables are intrinsically irrelevant. Their usefulness may depend on feature interactions, data quality and the model configuration.

## 6. Conclusion

The ablation study showed that removing weather and light variables slightly worsened predictive performance, while removing driver, vehicle, and road and location variables improved the validation metrics.

The experiment without vehicle variables achieved the best results among the four ablation experiments.

Overall, the results suggest that reducing the number of input features can improve the performance of the MLPRegressor on this dataset. Further investigation would be required to determine why certain feature groups reduce predictive performance.

The ablation results were saved in `data/ablation_results.csv`.