# Final Project — DATA-310 Machine Learning (Fall 2026)

Flight-price recommendation system ("buy now or wait"). Given a flight, it returns:
probability (%) the price drops, a low/normal/high label vs the route's history, and
the estimated saving in USD.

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
`../DS- Final Project.docx` is the official assignment. Hard requirements:
- Full Data Science Life Cycle (problem → acquisition → cleaning → EDA → modeling → evaluation).
- **At least 3** classification or regression algorithms, compared against each other.
- Train/test split + cross-validation + hyperparameter tuning.
- Metrics (accuracy, F1, RMSE, AUC) + visuals (confusion matrix, ROC); compare algorithms.
- Deliverables: report (PDF or notebook), well-documented code, `README.md`, presentation.

## Design decisions
- **Data:** `flights-dataset/Clean_Dataset.csv`, **Economy only** (~206,666 rows). Business is
  dropped; the `class` column becomes constant and is dropped.
- **Currency:** raw `price` is **INR**. Convert to **USD** via `config.INR_PER_USD` (≈76 ₹/$,
  Feb–Mar 2022; adjustable). Everything is reported in USD.
- **Time without `date`:** use `days_left` (1–49), a bijection of the 49-day window
  (2022-02-11 → 2022-03-31). The raw `economy.csv`/`business.csv` (which have `date`) are not used.
- **"Same flight" key:** `flight + source_city + destination_city + departure_time +
  arrival_time` (`config.FLIGHT_KEY`). **`flight` alone is wrong** — 983 of 1560 flights fly
  multiple routes.
- **Classification only.** The single model target is `price_drops` (1 if the future minimum is
  below the current price). `future_min_price` and `max_savings` build the label and the USD
  estimate; there is no regressor. Rows with no observed future (NaN `future_min_price`, ~8k)
  are dropped via `features.drop_unlabeled`.
- **Models:** `LogisticRegression` + `DecisionTreeClassifier` + `RandomForestClassifier`
  (`class_weight="balanced"`). Lead metrics: **ROC-AUC/F1**; accuracy alone misleads (target
  ~34/66). Required baselines: "never drops" (66 % accuracy) and "drops if the price is above
  the route median".
- **Saving in USD without regression:** expected value = `P(drop) × mean relative drop × price`.
  `models.drop_rate` returns the mean relative drop (fraction of price) on train rows where the
  price dropped; `models.expected_savings` multiplies it by the predicted probability and the
  current price, and reports 0 for a "buy" decision. Scored with MAE in USD
  (`evaluate.savings_metrics`).
- **Calibration:** `class_weight="balanced"` reweights the prior to 50/50, so probabilities are
  **not calibrated** to the ~34 % base rate. The threshold, the price level and the USD estimate
  are consistent with each other, but they are not a true posterior.
- **Route context:** `features.fit_price_context` builds per-route sorted prices + Q1/Q3 from the
  **train split only**; `price_percentile` and `price_level` use that reference. `recommend()`
  raises `ValueError` for an unseen route or `days_left > 49` instead of returning an invented
  probability.
- **Split:** by **whole flight** (`models.split_by_flight`, `GroupShuffleSplit`). Never a random
  row split — a train row's future minimum would read a test price (leakage).
- **Tuning:** a small manual loop (`models.train_models`) over three settings per model, with
  `GroupKFold(3)`, choosing by cross-validated ROC-AUC. `select_best` never looks at the test split.
- **Encoding:** `features.encode_features` uses `pd.get_dummies` (train columns reused on test);
  logistic regression wraps `StandardScaler` in a small `make_pipeline`.
- **Recommendation rule:** `days_left <= 1` → "Buy now (no time left)".

## Verified data gotchas
- `Clean_Dataset.csv`: 300,153 rows total, 206,666 Economy. UTF-8 **BOM** → read with
  `encoding="utf-8-sig"`; first column is an unnamed index → drop `Unnamed*`.
- Raw `economy.csv`/`business.csv` have comma thousands separators (`"5,953"`) and a different
  schema (`from`/`to`, `stop`, `time_taken`, `ch_code`+`num_code`). Avoid unless explicitly asked.
- Prices range ~1,105–123,071 INR (≈14.5–557 USD after conversion).
- `flight-prices-dataset-expedia/itineraries.csv` (29 GiB / 31 GB, 82,138,753 data rows,
  27 columns) must not be committed. `src/` does **not** read it; only `notebooks/04` does,
  for a transfer check. `elapsedDays` is broken (0/1/2 in 100 % of rows) → derive
  `days_left` from `flightDate − searchDate`; prices are already USD. The repeat history
  is **not** thin when whole itineraries are kept: within `days_left` 1–49 there are
  ≈5.59 M `legId`+`flightDate` groups and ≈73.4 M distinct group/search-date pairs
  (HyperLogLog, ±0.2 %), so ~92 % of search days have a later search to compare against.

## Code layout
`src/` is the single source of truth; notebooks are thin wrappers that call it.

```text
src/config.py     paths, currency, FLIGHT_KEY/ROUTE_KEY, FEATURES, decision constants
src/data.py       load -> economy filter -> INR/USD
src/features.py   build_targets, drop_unlabeled, price context, encode_features
src/models.py     flight_group, split_by_flight, train_models, select_best, savings
src/evaluate.py   classification/savings metrics, ROC + confusion plots
src/recommend.py  recommend() -> action, probability, level, USD saving
```

## Course conventions
Parent `../AGENTS.md` applies. Name files in kebab-case; in written deliverables keep the
original question wording and put answer text in blue `#4472C4`.
