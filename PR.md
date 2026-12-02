## Summary

Flight-price recommender for the DATA-310 final project, scoped as a **pure
classification** problem: predict `bajara_precio` ("will the price drop before
departure?") and turn the probability into a buy/wait decision, a low/normal/high
price level for the route, and an expected saving in USD.

No regressor is trained. The saving is estimated from the observed savings of the
training rows that landed in the same probability bin, which keeps a single target
and a single family of metrics.

```text
Clean_Dataset.csv (Economy, INR)
  → data.prepare_dataset              # keep Economy, INR → USD
  → features.build_temporal_targets   # precio_min_futuro, bajara_precio, ahorro_maximo
  → features.drop_unlabeled           # drop rows with no observable future
  → models.split_by_flight            # GroupShuffleSplit: no future-price leakage
  → features.PriceContext.fit(train)  # route percentile + Q1/Q3 from TRAIN only
  → models.train_classifiers (3)      # LogisticRegression / DecisionTree / RandomForest
  → models.select_best                # highest ROC-AUC
  → savings.SavingsEstimator          # mean USD per probability bin (out-of-fold)
  → evaluate.*                        # accuracy/F1/AUC, MAE in USD, ROC + confusion
  → recommend.recommend               # buy/wait + probability + level + savings (USD)
```

```text
final-project/
├── AGENTS.md                 # decisions + venv workflow
├── README.md                 # setup and how to run
├── requirements.txt · .gitignore
├── flights-dataset/          # Clean_Dataset.csv (data)
├── src/
│   ├── config.py             # paths, INR_PER_USD, GROUP_KEY/ROUTE_KEY, FEATURES, thresholds
│   ├── data.py               # load → economy filter → INR/USD
│   ├── features.py           # temporal targets + PriceContext
│   ├── models.py             # split_by_flight, 3 classifiers, select_best
│   ├── savings.py            # SavingsEstimator (USD per probability bin)
│   ├── evaluate.py           # metrics + plots
│   └── recommend.py          # Recommendation dataclass + recommend()
└── notebooks/                # 01-eda · 02-feature-engineering · 03-modeling
```

## Evidence

- **Before:** repo contained only `DS- Final Project.docx` and `flights-dataset/`; no code.
  Running the pipeline failed with `ModuleNotFoundError: No module named 'pandas'`.
- **After:** inside `.venv`, `notebooks/02` and `notebooks/03` execute end to end on the real
  data (198,514 labelled rows) and produce the comparison table, ROC/confusion plots, the
  USD MAE of the savings estimator and a worked `recommend()` call.

Smoke run of the full pipeline inside `.venv` (198,514 labelled rows; 159,270 train /
39,244 test by whole flight, `n_iter=4`, `GroupKFold(3)`):

```text
baseline "nunca baja"                      accuracy 0.666 · AUC 0.500
baseline "baja si precio ≥ mediana ruta"   accuracy 0.612 · F1 0.546 · AUC 0.634

                                   accuracy    F1    AUC
logistic_regression · train          0.674  0.592  0.746
logistic_regression · test           0.672  0.578  0.745
decision_tree · train                0.852  0.803  0.940
decision_tree · test                 0.807  0.739  0.895
random_forest · train                0.913  0.881  0.977
random_forest · test                 0.848  0.790  0.928

savings estimator (out-of-fold)     MAE 6.27 USD · "wait" on 39.1 % of rows,
                                    MAE 15.06 USD on those rows
recommend → Recommendation(accion='Compra hoy', probabilidad_bajada=0.14,
            nivel_precio='normal', ahorro_estimado_usd=0.0)
recommend(Madrid→Chicago) → ValueError: sin histórico de la ruta
recommend(days_left=120)  → ValueError: supera el horizonte observado (49 días)
```

## Requirements coverage (`DS- Final Project.docx`)

| Requirement | Where it is handled |
| --- | --- |
| Full Data Science Life Cycle | notebooks `01`→`03` plus `src/data`, `features`, `models`, `evaluate` |
| Problem defined as classification **or** regression | single classification target `bajara_precio` (no regressor) |
| At least 3 algorithms, compared | `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier` + two rule baselines |
| Train/test split + CV + tuning | `split_by_flight` (group split) + `RandomizedSearchCV(cv=3)` |
| Metrics: accuracy, F1, AUC (+ USD error) | `evaluate.classification_metrics` / `metrics_from_proba` / `savings_metrics` |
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
