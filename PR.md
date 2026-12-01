## Summary

Initial scaffold for the DATA-310 final project: a "buy today or wait?" flight-price
recommender. `src/` holds all logic; notebooks and the README are thin wrappers.

```text
Clean_Dataset.csv (Economy, INR)
  → data.prepare_dataset              # keep Economy, INR → USD
  → features.build_temporal_targets   # precio_min_futuro, bajara_precio, ahorro_maximo
  → features.drop_unlabeled           # drop rows with no observable future
  → features.add_price_context        # percentil_precio, nivel_precio
  → models.split_by_flight            # GroupShuffleSplit: no future-price leakage
  → models.train_classifiers (3) + train_regressor (1)
  → evaluate.*                        # ROC-AUC/F1, RMSE/MAE, ROC + confusion plots
  → recommend.recommend               # buy/wait + probability + level + savings (USD)
```

```text
final-project/
├── AGENTS.md                 # decisions + venv workflow
├── README.md                 # setup and how to run
├── requirements.txt · pytest.ini · .gitignore
├── flights-dataset/          # Clean_Dataset.csv (data)
├── src/
│   ├── config.py             # paths, INR_PER_USD, GROUP_KEY/ROUTE_KEY, FEATURES
│   ├── data.py               # load → economy filter → INR/USD
│   ├── features.py           # temporal targets + route price context
│   ├── models.py             # split_by_flight, 3 classifiers, 1 regressor
│   ├── evaluate.py           # metrics + plots
│   └── recommend.py          # Recommendation dataclass + recommend()
├── notebooks/                # 01-eda · 02-feature-engineering · 03-modeling
└── tests/                    # data, features, split (6 tests)
```

## Evidence

- **Before:** repo contained only `DS- Final Project.docx` and `flights-dataset/`; no code.
  Running the pipeline failed with `ModuleNotFoundError: No module named 'pandas'`.
- **After:** inside `.venv`, `python -m pytest` → `6 passed`. A 4k-row smoke run of the real
  data produced (illustrative, `n_iter=1`):

```text
labelled rows: 198514 | NaN in precio_min_futuro: 0
logistic_regression {'accuracy': 0.649, 'f1': 0.556, 'roc_auc': 0.716}
decision_tree       {'accuracy': 0.714, 'f1': 0.611, 'roc_auc': 0.758}
random_forest       {'accuracy': 0.660, 'f1': 0.566, 'roc_auc': 0.745}
regressor           {'rmse': 19.38, 'mae': 10.15, 'r2': 0.82}
recommend: Recommendation(accion='Compra hoy', probabilidad_bajada=0.35,
           nivel_precio='normal', ahorro_estimado_usd=2.52)
```

## Requirements coverage (`DS- Final Project.docx`)

| Requirement | Where it is handled |
| --- | --- |
| Full Data Science Life Cycle | notebooks `01`→`03` plus `src/data`, `features`, `models`, `evaluate` |
| At least 3 algorithms, compared | 3 classifiers (`logistic_regression`, `decision_tree`, `random_forest`) + `RandomForestRegressor` |
| Train/test split + CV + tuning | `split_by_flight` (group split) + `RandomizedSearchCV(cv=3)` |
| Metrics: accuracy, F1, RMSE, AUC | `evaluate.classification_metrics` / `regression_metrics` |
| Visualizations: confusion matrix, ROC | `evaluate.plot_roc_curves`, `plot_confusion_matrix` |
| Report (PDF or notebook) | `notebooks/` (export to PDF) |
| Well-documented code | `src/` modules with docstrings |
| `README.md` with run instructions | `README.md` (venv + pytest + jupyter) |
| Presentation | pending (slide summary of approach + findings) |

## Merge Danger

**Door:** two-way — additive scaffold only, nothing destructive; fully reversible by deleting
the new files/commit.

**Blast Radius:** low — brand-new greenfield repo with no downstream consumers. The only heavy
artefact is the ~55 MB of CSVs under `flights-dataset/`; `.venv/` and caches are gitignored.
