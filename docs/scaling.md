# Step 4 — Scaling and Encoding Comparison for MLPRegressor

## 1. Purpose of Step 4

The purpose of Step 4 is to investigate how preprocessing techniques, particularly feature scaling and categorical encoding, affect the performance of the MLPRegressor model.

In Machine Learning, preprocessing is an important part of the learning pipeline. Features may have different scales, different types, and different representations. These differences can affect how certain algorithms learn patterns from data.

Our assigned algorithm is MLPRegressor, a neural network model that learns by adjusting weights through gradient-based optimization.

In this phase, we investigate two main questions:

1. Does StandardScaler improve the performance of MLPRegressor?
2. Does the encoding strategy (One-Hot Encoding or Mixed Encoding) affect the model's performance?

Instead of assuming that scaling is beneficial, we experimentally test its impact using cross-validation.

---

## 2. Why is Scaling Important for MLPRegressor?

MLPRegressor is a neural network that learns by updating its weights using an optimization algorithm. In our experiment, we use the Adam optimizer.

During training, the model calculates errors, propagates them backward through the network, and adjusts its weights to reduce the loss function.


# 3. Cell-by-Cell Explanation

## Cell 1 — Imports

### Purpose

Import the libraries required for data processing, preprocessing, model training, cross-validation, and visualization.


### General idea

We prepare the tools required to build and evaluate different preprocessing pipelines without manually transforming the dataset for each experiment.

---

## Cell 2 — Load the Clean Dataset

### Purpose

Load the dataset previously cleaned and exported during the earlier phases.

### What we do

We search for `dataset_clean.csv` in several possible locations.

We then load the file using Pandas.

### Why?

The cleaned dataset is the starting point for this experiment.

We do not repeat the previous cleaning phase. We reuse the dataset created earlier.

---

## Cell 3 — Select the Training Data

### Purpose

Separate the training split from the test split.

### What we do

We select rows where:

`split_ref == "train"`

We then separate the dataset into:

- X_train: input features.
- y_train: target variable.

The target is:

`Number_of_casualties`

We remove the target column and `split_ref` from the feature matrix.

### Why?

The test split must remain untouched until the final evaluation.

Using the test split during preprocessing comparisons could influence our decisions and lead to an overly optimistic final evaluation.

Therefore, Step 4 uses only the training data.

---

## Cell 4 — Identify Feature Types

### Purpose

Identify the different types of features so that we can apply the appropriate preprocessing.

### What we do

We classify the features into three groups.

### A. Numerical features

Features containing numerical values.

In our dataset:

`Number_of_vehicles_involved`

This feature is numerical and can be standardized using StandardScaler.

### B. Ordinal features

Features whose categories represent an ordered progression.

We identify possible ordinal features using predefined keywords:

- `age_band`
- `experience`
- `service_year`
- `service_years`

This identifies:

- `Age_band_of_driver`
- `Driving_experience`
- `Service_year_of_vehicle`

These are candidates for Ordinal Encoding.

### C. Nominal features

Categorical features without an inherent order.

Examples include:

- `Weather_conditions`
- `Type_of_collision`
- `Drivers_gender`
- `Road_surface_type`

These features are candidates for One-Hot Encoding.

### Why?

Different categorical variables have different properties.

Ordinal Encoding can be appropriate when categories represent a meaningful progression.

One-Hot Encoding is appropriate for nominal categories because it does not impose an artificial order.

---

## Cell 5 — Check Ordinal Categories

### Purpose

Inspect the categories of the variables identified as ordinal candidates.

### What we do

We display the frequency of each category using:

`value_counts(dropna=False)`

This includes missing values in the displayed counts.

### Why?

Keyword-based identification is only a preliminary classification.

We need to verify:

- Whether the categories are genuinely ordinal.
- Whether their order is meaningful.
- Whether missing values or unknown values are present.
- Whether some categories should be treated as special values rather than ordered values.

### Important limitation

OrdinalEncoder does not automatically understand the semantic order of categories.

For example, categories such as:

- Below 1yr
- 1-2yr
- 2-5yr
- 5-10yr
- Above 10yr

must be explicitly ordered if we want the encoded values to represent this progression correctly.

An automatically inferred alphabetical order may not correspond to the actual order.

Therefore, this inspection is important before interpreting the Mixed Encoding results.

---

## Cell 6 — Define MLPRegressor Parameters

### Purpose

Define the neural network configuration used in all four experiments.

### Parameters

| Parameter | Value | Meaning |
|---|---|---|
| activation | ReLU | Activation function used in the hidden layer |
| solver | Adam | Optimization algorithm |
| alpha | 0.0001 | L2 regularization parameter |
| batch_size | 32 | Number of observations processed per batch |
| max_iter | 500 | Maximum training iterations |
| early_stopping | True | Stop training when validation performance stops improving |
| random_state | 42 | Reproducibility |

### Why?

We keep the model configuration identical across the four experiments.

The only differences should come from preprocessing.

This makes the comparison more meaningful because we are not changing the model architecture or its hyperparameters between configurations.

---

## Cell 7 — Configuration A: One-Hot Encoding with Scaling

### Purpose

Build the preprocessing pipeline for Configuration A.

### Numerical features

The numerical feature is processed using:

1. SimpleImputer with median strategy.
2. StandardScaler.

### Categorical features

All categorical features are processed using:

1. SimpleImputer with most-frequent strategy.
2. OneHotEncoder with `handle_unknown="ignore"`.

### Why?

This configuration represents the One-Hot Encoding strategy with scaling applied to numerical features.

One-Hot encoded categorical features are not scaled.

This allows us to compare the effect of numerical scaling without unnecessarily standardizing binary categorical indicators.

---

## Cell 8 — Configuration B: One-Hot Encoding without Scaling

### Purpose

Build the preprocessing pipeline for Configuration B.

### Numerical features

The numerical feature is processed using:

1. SimpleImputer with median strategy.

StandardScaler is not applied.

### Categorical features

Categorical features are processed using:

1. SimpleImputer with most-frequent strategy.
2. OneHotEncoder.

### Why?

Configuration B is the counterpart of Configuration A.

The categorical preprocessing remains the same.

The difference is that the numerical feature is not standardized.

Therefore, comparing A and B allows us to investigate the impact of scaling under the One-Hot Encoding strategy.

---

## Cell 9 — Configuration C: Mixed Encoding with Scaling

### Purpose

Build the preprocessing pipeline using a mixed encoding strategy with scaling.

### Numerical features

1. Median imputation.
2. StandardScaler.

### Nominal features

1. Most-frequent imputation.
2. OneHotEncoder.

### Ordinal features

1. Most-frequent imputation.
2. OrdinalEncoder.
3. StandardScaler.

The OrdinalEncoder is configured to handle unknown values by assigning them -1.

### Why?

Mixed Encoding uses different encoding methods according to the nature of the categorical variables.

Nominal variables are One-Hot encoded.

Ordinal variables are represented using integer codes.

Scaling is applied to numerical features and ordinal encoded features.

This configuration allows us to investigate the impact of scaling in the mixed encoding pipeline.

### Important limitation

The category order must be verified.

The code uses OrdinalEncoder with automatically inferred category order unless explicit category ordering is provided.

The resulting codes may not correspond to the semantic order of categories.

Therefore, this experiment should be interpreted with that limitation in mind.

---

## Cell 10 — Configuration D: Mixed Encoding without Scaling

### Purpose

Build the mixed encoding pipeline without scaling.

### Numerical features

1. Median imputation.
2. No scaling.

### Nominal features

1. Most-frequent imputation.
2. OneHotEncoder.

### Ordinal features

1. Most-frequent imputation.
2. OrdinalEncoder.
3. No scaling.

### Why?

Configuration D is the counterpart of Configuration C.

The encoding strategy is the same, but scaling is removed from numerical and ordinal encoded features.

Comparing C and D allows us to investigate the effect of scaling within the mixed preprocessing strategy.

---

## Cell 11 — Define the Four Experiments

### Purpose

Store the four preprocessing configurations in a dictionary.

### What we do

We associate each experiment name with its corresponding preprocessing object.

- A: One-Hot Encoding with scaling.
- B: One-Hot Encoding without scaling.
- C: Mixed Encoding with scaling.
- D: Mixed Encoding without scaling.

### Why?

This makes it easier to run all experiments using the same evaluation loop.

Instead of manually executing separate evaluation code for each configuration, we iterate over the dictionary.

---

## Cell 12 — Configure Cross-Validation

### Purpose

Define the evaluation strategy.

### RepeatedKFold

We use:

- n_splits = 5.
- n_repeats = 3.
- random_state = 42.

This produces 15 validation evaluations.

### Scoring metrics

We use three regression metrics.

#### MAE — Mean Absolute Error

MAE measures the average absolute difference between the actual values and predicted values.

MAE = mean(|y - y_pred|)

Lower values indicate better performance.

#### RMSE — Root Mean Squared Error

RMSE measures the square root of the average squared prediction error.

RMSE = sqrt(mean((y - y_pred)²))

Lower values indicate better performance.

RMSE penalizes large errors more strongly than MAE.

#### R² — Coefficient of Determination

R² measures how much of the target variability is explained by the model relative to a constant mean prediction baseline.

Higher values are generally better.

An R² of zero indicates performance equivalent to predicting the mean in terms of the R² reference calculation.

An R² below zero indicates worse performance than that reference.

---

## Cell 13 — Run the Four Experiments

### Purpose

Evaluate the MLPRegressor under each preprocessing configuration.

### What we do

For each experiment:

1. Create a Pipeline.
2. Add the preprocessing step.
3. Add MLPRegressor.
4. Run cross_validate using RepeatedKFold.
5. Collect the evaluation results.

### Pipeline

The pipeline combines preprocessing and model training.

This ensures that the preprocessing transformations are fitted within each training fold.

### cross_validate

The function evaluates the complete pipeline across all 15 folds.

For every fold:

- The preprocessing is fitted on the fold training data.
- The MLP is trained on the transformed training data.
- The model is evaluated on the validation fold.

### Why?

This provides a consistent evaluation procedure for all four experiments.

It also helps prevent preprocessing leakage because transformations are fitted independently within each fold.

---

## Cell 14 — Build and Display the Results Table

### Purpose

Summarize the performance of all four experiments.

### What we do

We calculate the mean and standard deviation of:

- MAE.
- RMSE.
- R².

We also collect:

- Average training time.
- Average scoring time.

### Why?

The results table allows us to compare the configurations quantitatively.

The mean values summarize the average performance across the 15 validation evaluations.

The standard deviations provide information about variability across the folds.

The training time provides an indication of computational cost.

### Important

The scoring time reported by cross_validate is not exclusively prediction time.

It includes the time required for scoring on the validation fold and should not be interpreted as a pure prediction latency measurement.

---

## Cell 15 — Scaling Comparison

### Purpose

Compare the configurations that differ mainly in scaling.

### Comparisons

- A versus B.
- C versus D.

### A versus B

Both use One-Hot Encoding.

A uses StandardScaler on numerical features.

B does not.

### C versus D

Both use Mixed Encoding.

C scales numerical and ordinal encoded features.

D does not.

### Why?

These comparisons allow us to examine whether StandardScaler improves the performance of MLPRegressor under the two preprocessing strategies.

---

## Cell 16 — Encoding Strategy Comparison

### Purpose

Compare the overall preprocessing strategies.

### Comparisons

- A versus C: preprocessing strategies with scaling.
- B versus D: preprocessing strategies without scaling.

### Why?

These comparisons allow us to examine the differences between One-Hot Encoding and Mixed Encoding configurations.

However, these are broader comparisons because the handling of ordinal features and the scaling behavior also differ.

They should not be interpreted as isolated tests of the encoding method alone.

---

## Cell 17 — MAE Visualization

### Purpose

Visualize the mean MAE of the four experiments.

### What we do

We create a bar chart containing:

- A — One-Hot with scaling.
- B — One-Hot without scaling.
- C — Mixed with scaling.
- D — Mixed without scaling.

### Why?

The chart makes it easier to identify the configuration with the lowest average absolute prediction error.

Lower MAE indicates better average prediction accuracy.

---

## Cell 18 — RMSE Visualization

### Purpose

Visualize the mean RMSE of the four experiments.

### What we do

We create a bar chart showing the RMSE values of all four configurations.

### Why?

The chart helps compare the configurations based on squared-error sensitivity.

RMSE penalizes large errors more strongly than MAE.

A lower RMSE indicates better performance according to this metric.

---

## Cell 19 — R² Visualization

### Purpose

Visualize the mean R² of the four experiments.

### What we do

We create a bar chart showing the R² values.

### Why?

The chart allows us to compare how much of the target variability is explained by the different configurations.

Higher R² values indicate better performance according to this metric.

---



