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
- **Classification only.** The single model target is `bajara_precio` (1 if future min <
  current price). `precio_min_futuro` and `ahorro_maximo` (current − future min, ≥0) build
  the label and feed the savings estimator; **there is no regressor** (the docx asks for
  "classification **or** regression", not both). Rows with **no observed future** (NaN
  `precio_min_futuro`, ~8k) are dropped via `features.drop_unlabeled`.
- **Models:** `LogisticRegression` + `DecisionTreeClassifier` + `RandomForestClassifier`
  (`class_weight='balanced'`). Lead metrics: **ROC-AUC/F1**; accuracy alone misleads
  (target ~34/66). `class_weight='balanced'` reweights the prior to 50/50, so probabilities
  are **not calibrated** to the 34 % base rate; threshold and savings bins are consistent
  with each other but not with a real posterior. Required baselines: "never drops" (66 %
  accuracy) and "drops if price above the route median" — a model that does not beat them
  contributes nothing.
- **Savings in USD without regression:** `savings.SavingsEstimator` stores the mean
  observed saving per predicted-probability bin (an expected value that already weights
  the no-drop cases), fitted from **out-of-fold** probabilities
  (`fit_from_classifier`, CV grouped by flight), and is scored with **MAE in USD**
  (`evaluate.savings_metrics`). Reported saving is 0 when the decision is "buy today".
- **Route context:** `features.PriceContext` (per-route sorted prices + Q1/Q3) is fitted on
  the **train split only**; percentile and level of test rows come from train. `recommend()`
  raises `ValueError` for an unseen route or `days_left > MAX_HORIZON_DAYS` (49) instead of
  returning an invented probability.
- **Split:** by **whole flight** (`models.split_by_flight`, `GroupShuffleSplit`). Never a random
  row split — a train row's future minimum would read a test price (leakage).
- **Tuning:** `RandomizedSearchCV` with 3 **flight-grouped** folds (`GroupKFold`), not
  GridSearch on 200k rows. `select_best` picks by cross-validated ROC-AUC, never by the
  test split.
- **Recommendation rule:** `days_left <= 1` → "buy today" (no margin to wait).

## Verified data gotchas
- `Clean_Dataset.csv`: 300,153 rows total, 206,666 Economy. UTF-8 **BOM** → read with
  `encoding="utf-8-sig"`; first column is an unnamed index → drop `Unnamed*`.
- Raw `economy.csv`/`business.csv` have comma thousands separators (`"5,953"`) and a different
  schema (`from`/`to`, `stop`, `time_taken`, `ch_code`+`num_code`). Avoid unless explicitly asked.
- Prices range ~1,105–123,071 INR (≈14.5–557 USD after conversion).
- The old `add_price_context` computed the percentile over the whole frame (test included);
  `PriceContext` now builds both percentile and quartiles from the reference split only.
- `flight-prices-dataset-expedia/itineraries.csv` (29 GB, 82.1 M rows, 27 columns) is **not
  used by the pipeline** and must not be committed. If ever used: `elapsedDays` is broken
  (0/1/2 in 100 % of rows — derive `days_left` from `flightDate − searchDate`), each `legId`
  has a median of 1 observation (thin panel), and prices are already USD.

## Code layout
`src/` is the single source of truth; notebooks are thin wrappers that call it.

```text
src/config.py     paths, currency, GROUP_KEY/ROUTE_KEY, FEATURES, decision constants
src/data.py       load -> economy filter -> INR/USD
src/features.py   build_temporal_targets, drop_unlabeled, PriceContext, add_price_context
src/models.py     build_preprocessor, split_by_flight, train_classifiers, select_best
src/savings.py    SavingsEstimator (mean USD per probability bin)
src/evaluate.py   classification/savings metrics, ROC + confusion plots
src/recommend.py  Recommendation dataclass + recommend()
```

## Course conventions
Parent `../AGENTS.md` applies. Name files in kebab-case; in written deliverables keep the
original question wording and put answer text in blue `#4472C4`.
