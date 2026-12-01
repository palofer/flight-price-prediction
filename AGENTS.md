# Final Project — DATA-310 Machine Learning (Fall 2026)

Flight-price recommendation system ("buy now or wait"). Given a flight, it returns:
probability (%) the price drops, a low/normal/high label vs the route's history, and
the estimated maximum saving in USD.

Repo: <https://github.com/palofer/flight-price-prediction.git>

## Environment (always use the venv)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest              # 6 tests on data/features/split
jupyter lab                   # run notebooks/
```

Python 3.14 here; installed: pandas 3.x, numpy 2.x, scikit-learn 1.9.x. Do not run the
pipeline with the system Python (no pandas/sklearn installed there).

## Authoritative spec
`DS- Final Project.docx` is the official assignment. Hard requirements:
- Full Data Science Life Cycle (problem → acquisition → cleaning → EDA → modeling → evaluation).
- **At least 3** classification or regression algorithms, compared against each other.
- Train/test split + cross-validation + hyperparameter tuning.
- Metrics (accuracy, F1, RMSE, AUC) + visuals (confusion matrix, ROC); compare algorithms.
- Deliverables: report (PDF or notebook), well-documented code, `README.md`, presentation.

## Locked design decisions (do not silently change)
- **Data:** `flights-dataset/Clean_Dataset.csv`, **Economy only** (~206,666 rows). Business is
  dropped (noise, different price scale); the `class` column becomes constant and is dropped.
- **Currency:** raw `price` is **INR**. Convert to **USD** via `config.INR_PER_USD` (≈76 ₹/$,
  Feb–Mar 2022; adjustable). Everything reported in USD.
- **Time without `date`:** use `days_left` (1–49), a bijection of the 49-day window
  (2022-02-11 → 2022-03-31). The raw `economy.csv`/`business.csv` (which have `date`) are **not**
  needed and should not be reintroduced.
- **"Same flight" key:** `flight + source_city + destination_city + departure_time +
  arrival_time`. **`flight` alone is wrong** — 983 of 1560 flights fly multiple routes.
- **Targets:** `bajara_precio` (1 if future min < current price), `precio_min_futuro`
  (regression target), `ahorro_maximo` = current − future min (derived, ≥0). Rows with **no
  observed future** (NaN `precio_min_futuro`, ~8k) are dropped via `features.drop_unlabeled`.
- **Models:** `LogisticRegression` + `DecisionTreeClassifier` + `RandomForestClassifier`
  (classification, `class_weight='balanced'`) + `RandomForestRegressor` (regression).
  Lead metrics: **ROC-AUC/F1** (classification), **RMSE/MAE** (regression). Accuracy alone
  misleads: the target is ~34/66.
- **Split:** by **whole flight** (`models.split_by_flight`, `GroupShuffleSplit`). Never a random
  row split — a train row's future minimum would read a test price (leakage).
- **Tuning:** `RandomizedSearchCV`, 3 folds (not GridSearch on 200k rows).
- **Recommendation rule:** `days_left <= 1` → "buy today" (no margin to wait).

## Verified data gotchas
- `Clean_Dataset.csv`: 300,153 rows total, 206,666 Economy. UTF-8 **BOM** → read with
  `encoding="utf-8-sig"`; first column is an unnamed index → drop `Unnamed*`.
- Raw `economy.csv`/`business.csv` have comma thousands separators (`"5,953"`) and a different
  schema (`from`/`to`, `stop`, `time_taken`, `ch_code`+`num_code`). Avoid unless explicitly asked.
- Prices range ~1,105–123,071 INR (≈14.5–557 USD after conversion).

## Code layout
`src/` is the single source of truth; notebooks are thin wrappers that call it.

```text
src/config.py     paths, currency, GROUP_KEY/ROUTE_KEY, FEATURES
src/data.py       load -> economy filter -> INR/USD
src/features.py   build_temporal_targets, drop_unlabeled, add_price_context
src/models.py     build_preprocessor, split_by_flight, train_classifiers, train_regressor
src/evaluate.py   classification/regression metrics, ROC + confusion plots
src/recommend.py  Recommendation dataclass + recommend()
```

## Course conventions
Parent `../AGENTS.md` applies. Name files in kebab-case; in written deliverables keep the
original question wording and put answer text in blue `#4472C4`.
