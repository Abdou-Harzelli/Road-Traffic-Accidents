# Comparison with the other G1 regression pairs

Final-test scores for `T7Vr1-B6` (ours) and the results exported by pairs B1, B2, B3 and B4
(`T7Vr1-B1_results.csv`, `results_T7Vr1-B2.csv`, `T7Vr1-B3_results.csv`,
`T7Vr1-B4_results.csv`):

| Pair | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| B3 | SVR | **0.618** | 1.156 | −0.191 |
| **B6 (ours)** | MLP `(16,)`, lr 0.01 | 0.676 | 1.017 | 0.078 |
| B4 | Random Forest | 0.699 | **0.979** | **0.145** |
| B2 | KNN | 0.710 | 1.011 | −0.005 |
| B1 | ElasticNet | 0.757 | 1.047 | 0.022 |

B3's SVR has the lowest MAE but a strongly negative R²: like the median baseline
(MAE 0.587, R² −0.307), it mostly predicts near the mode, so its small absolute errors hide
much larger ones. Our MLP has the lowest MAE among the models that beat the mean baseline
in R², while the Random Forest (B4) has the best RMSE and R². All models only modestly beat
the mean baseline (MAE 0.770), confirming the weak signal.
