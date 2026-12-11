# Road Traffic Accidents — Addis Ababa (Th7, G1)

Machine-learning mini-project on the *Addis Ababa City Road Traffic Accident Severity Dataset*

regression of the **number of casualties** from the
circumstances of the accident, with an `MLPRegressor` and a `DummyRegressor(mean)` baseline.
Reference split: `KFold(5) × 3 repeats`; tuned hyperparameters `hidden_layer_sizes` and
`learning_rate_init`.

## Contents

```
data/
  Addis_Ababa_city_RTA.csv     raw dataset (not committed; download from figshare)
  dataset_clean.csv            generated: cleaned data + split_ref (train/test)
  T7Vr1-B6_results.csv         generated: one row per experiment
  leakage_check.csv            generated: raw Time vs numeric Hour diagnostic
notebook/
  Results_export.ipynb         the whole study, self-contained (Run All)
docs/
  PROJECT.md                   full documentation (methodology, results, discussion)
  comparison.md                short comparison with pairs B1, B2, B3 and B4
requirements.txt
```

## How to run

1. Install the pinned dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Download `Addis_Ababa_city_RTA.csv` from the figshare link and put it in `data/`.
3. Open `notebook/Results_export.ipynb` and **Run All** (about 5–10 minutes on 8 cores).
   The notebook rebuilds cleaning, the reference split, the pipelines and every
   experiment from the raw CSV, then rewrites `data/dataset_clean.csv` and
   `data/T7Vr1-B6_results.csv`.

`FAST = True` in the first code cell runs a quick smoke test; never submit its output.
