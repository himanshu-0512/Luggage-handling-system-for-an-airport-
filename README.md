# Airport Luggage Handling System — Jam & Collision Prediction

**Lab Design for Industry 4.0, SoSe 2026 — Data Analytics deliverable**
**Use Case 1:** Predict jams and collisions at the transfer point where three counter belts merge onto the common belt.

---

## 1. What this project does

The `luggage_dataset.csv` records one row per bag handled by a baggage
lane, including bag properties, belt/motor sensor readings, and whether
a jam occurred (`jam_event`). Jams are rare — only **208 of 32,390**
bags (0.64%) — so this is treated as an **imbalanced binary
classification** problem.

The pipeline:
1. Loads and cleans the data (duplicate removal, median imputation of
   missing sensor readings — ~1% of numeric cells).
2. Runs exploratory data analysis (class balance, gap-vs-jam,
   rigidity/weight-vs-jam, correlation heatmap).
3. Engineers two extra features (bag volume, bag footprint, hour of day).
4. Removes columns that would leak the outcome of a jam
   (`delay_s`, `quality_score`, `efficiency_pct`, `cycle_time_s`,
   `throughput_bph`, `energy_kwh`, `RUL_cycles`, `event_failure`,
   `is_censored`, `fault_progress`) — see the docstring in
   `src/preprocessing.py` for the full justification.
5. Trains and compares two models:
   - **Random Forest Classifier** (primary/chosen algorithm)
   - **Logistic Regression** (interpretable baseline)
6. Evaluates both with ROC-AUC, PR-AUC, precision/recall/F1 and
   confusion matrices (accuracy alone is misleading for a 0.6% positive
   rate).
7. Saves all figures, metrics, and the trained model to `outputs/`.

## 2. Why Random Forest?

- Sensor/bag features are on very different scales and likely have
  non-linear relationships to jam risk (e.g. risk spikes only below a
  gap threshold) — tree ensembles capture this without scaling or
  manual interaction terms.
- `class_weight="balanced"` re-weights the rare jam class during
  training, without needing an external oversampling library.
- Robust to outliers/irrelevant sensor columns.
- Gives feature importances that we can relate back to the
  assignment's stated causes of jams (small gaps, heavy bags,
  soft/irregular bags) — see `outputs/figures/feature_importance.png`.

Logistic Regression is included as a simple, interpretable baseline for
comparison; in this dataset it achieves higher recall (catches more
jams) but with many more false alarms, illustrating the classic
precision/recall trade-off — worth discussing in your report/presentation.

## 3. Project structure

```
luggage_jam_project/
├── data/
│   └── luggage_dataset.csv          # dataset (already included)
├── src/
│   ├── data_loader.py               # CSV loading
│   ├── preprocessing.py             # cleaning, feature engineering, leakage removal
│   ├── train_model.py               # pipeline + model definitions
│   ├── evaluate.py                  # metrics + evaluation plots
│   └── visualize.py                 # EDA plots
├── outputs/                         # created when you run main.py
│   ├── figures/*.png
│   ├── metrics_RandomForest.txt
│   ├── metrics_LogisticRegression.txt
│   └── jam_prediction_random_forest_model.joblib
├── main.py                          # run this
├── requirements.txt
└── README.md
```

## 4. How to run it (step by step)

### Step 1 — Install Python
You need **Python 3.9+**. Check with:
```bash
python3 --version
```

### Step 2 — Unzip the project
```bash
unzip luggage_jam_project.zip
cd luggage_jam_project
```

### Step 3 — Create a virtual environment (recommended)
```bash
python3 -m venv venv
```
Activate it:
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  venv\Scripts\Activate.ps1
  ```

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Run the pipeline
```bash
python main.py
```

The dataset (`data/luggage_dataset.csv`) is already included, so this
runs end-to-end with no extra setup. You'll see progress printed to the
console, and after ~10–20 seconds it will finish.

### Step 6 — Look at the results
- `outputs/figures/` — all EDA and evaluation plots (PNG)
- `outputs/metrics_RandomForest.txt` / `metrics_LogisticRegression.txt` — text reports
- `outputs/jam_prediction_random_forest_model.joblib` — the trained model, reloadable with:
  ```python
  import joblib
  model = joblib.load("outputs/jam_prediction_random_forest_model.joblib")
  model.predict(new_data_df)   # new_data_df must have the same feature columns
  ```

## 5. Results summary (from the included run)

| Model               | ROC-AUC | PR-AUC (avg. precision) |
|---------------------|---------|--------------------------|
| Random Forest        | ~0.96   | ~0.24                    |
| Logistic Regression  | ~0.98   | ~0.25                    |

Both models rank jams far better than chance (ROC-AUC ~0.96–0.98). The
PR-AUC values (~0.24) are naturally modest because the positive class
is under 1% of the data — for context, a random classifier would score
~0.006 PR-AUC here, so both models are strongly outperforming chance
at actually finding jams. This gap between a very high ROC-AUC and a
lower PR-AUC is expected and worth explaining in your report: it's the
standard signature of a rare-event detection problem, not a modeling error.

## 6. Notes for your report/presentation

- State clearly: **algorithm used = Random Forest Classifier**
  (with Logistic Regression as baseline), **why** (see Section 2), and
  **what the output means** (a jam-risk probability per bag; the top
  drivers are gap-to-previous-bag, vibration, and bag rigidity/weight —
  matching the assignment's description of jam causes).
- Feel free to re-run with different `test_size`, `n_estimators`, or
  add SMOTE/oversampling if you want to push recall further — this is
  a good discussion point for "future work" in the report.
