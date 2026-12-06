## Summary

Flight-price recommender for the DATA-310 final project, scoped as a **pure
classification** problem: predict `price_drops` ("will the price drop before
departure?") and turn the probability into a buy/wait decision, a low/normal/high
price level for the route, and an expected saving in USD.

No regressor is trained. The saving is the expected value
`P(drop) × mean relative drop × price`, where the mean relative drop is measured on
the training rows that actually dropped. That keeps a single target and a single
family of metrics.

```text
Clean_Dataset.csv (Economy, INR)
  → data.load_data                       # keep Economy, INR → USD
  → features.build_targets               # future_min_price, price_drops, max_savings
  → features.drop_unlabeled              # drop rows with no observable future
  → models.split_by_flight               # GroupShuffleSplit: no future-price leakage
  → features.fit_price_context(train)    # route percentile + Q1/Q3 from TRAIN only
  → features.add_price_context           # price_percentile + price_level on every row
  → features.encode_features             # one-hot dummies, train columns reused on test
  → models.train_models (3)              # LogisticRegression / DecisionTree / RandomForest
  → models.select_best                   # highest cross-validated ROC-AUC
  → models.drop_rate                     # mean relative drop on train rows that dropped
  → models.expected_savings              # P(drop) × relative drop × price, 0 on "buy"
  → evaluate.*                           # accuracy/F1/AUC, MAE in USD, ROC + confusion
  → recommend.recommend                  # buy/wait + probability + level + savings (USD)
```

```text
final-project/
├── AGENTS.md                 # decisions + venv workflow
├── README.md                 # setup and how to run
├── requirements.txt · .gitignore
├── flights-dataset/          # Clean_Dataset.csv (data)
├── src/
│   ├── config.py             # paths, INR_PER_USD, FLIGHT_KEY/ROUTE_KEY, FEATURES, decision
│   │                         # threshold, 49-day horizon
│   ├── data.py               # load → economy filter → INR/USD
│   ├── features.py           # targets + route price context + one-hot encoding
│   ├── models.py             # split_by_flight, 3 classifiers, select_best, savings helpers
│   ├── evaluate.py           # metrics + plots
│   └── recommend.py          # recommend() → action, probability, level, USD saving
└── notebooks/                # 01-eda · 02-feature-engineering · 03-modeling
```

## Evidence

- **Before:** repo contained only `DS- Final Project.docx` and `flights-dataset/`; no code.
  Running the pipeline failed with `ModuleNotFoundError: No module named 'pandas'`.
- **After:** inside `.venv`, `notebooks/02` and `notebooks/03` execute end to end on the real
  data (198,514 labelled rows) and produce the comparison table, ROC/confusion plots, the
  USD MAE of the saving estimate and a worked `recommend()` call.

Smoke run of the full pipeline inside `.venv` (198,514 labelled rows; 159,270 train /
39,244 test by whole flight, `GroupKFold(3)`, three settings per model):

```text
baseline "never drops"                     accuracy 0.666 · AUC 0.500
baseline "drops if price ≥ route median"   accuracy 0.612 · F1 0.546 · AUC 0.634

                                   accuracy    F1    AUC
logistic_regression · train          0.674  0.592  0.746
logistic_regression · test           0.671  0.578  0.745
decision_tree · train                0.852  0.803  0.940
decision_tree · test                 0.807  0.739  0.895
random_forest · train                0.909  0.876  0.975
random_forest · test                 0.843  0.785  0.926

mean relative drop when the price drops   0.187
saving estimate on the test split         MAE 5.71 USD · "wait" on 39.6 % of rows,
                                          MAE 13.44 USD on those rows
recommend → {'action': 'Buy now', 'drop_probability': 0.147,
             'price_level': 'normal', 'estimated_savings_usd': 0.0}
recommend(Madrid→Chicago) → ValueError: No history for route Madrid -> Chicago
recommend(days_left=120)  → ValueError: days_left=120 is beyond the 49-day horizon
```

## Requirements coverage (`DS- Final Project.docx`)

| Requirement | Where it is handled |
| --- | --- |
| Full Data Science Life Cycle | notebooks `01`→`03` plus `src/data`, `features`, `models`, `evaluate` |
| Problem defined as classification **or** regression | single classification target `price_drops` (no regressor) |
| At least 3 algorithms, compared | `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier` + two rule baselines |
| Train/test split + CV + tuning | `models.split_by_flight` (group split) + `GroupKFold(3)` sweep in `models.train_models` |
| Metrics: accuracy, F1, AUC (+ USD error) | `evaluate.metrics_from_proba` / `model_metrics` / `savings_metrics` |
| Visualizations: confusion matrix, ROC | `evaluate.plot_roc_curves`, `plot_confusion_matrix` |
| Report (PDF or notebook) | `notebooks/` (export to PDF) |
| Well-documented code | `src/` modules with docstrings |
| `README.md` with run instructions | `README.md` (venv + jupyter) |
| Presentation | pending (slide summary of approach + findings) |

## Merge Danger

**Door:** two-way — additive scaffold plus the removal of the regressor; nothing destructive.

**Blast Radius:** low — greenfield repo with no downstream consumers. The only heavy artefact
is the ~55 MB of CSVs under `flights-dataset/`; `.venv/`, caches and the 29 GB Expedia
dataset are gitignored.
