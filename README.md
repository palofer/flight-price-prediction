# Buy now or wait? — Flight Price Prediction

A system that, given a flight, recommends whether to **buy now or wait**. It returns:

1. The **probability (%)** that the price drops before departure.
2. A **low / normal / high** price level for the route.
3. The **estimated saving in USD** if you wait.

Final project for **DATA-310 Machine Learning (Fall 2026)**.

## Problem

**Binary classification.** The target is `price_drops`:

> 1 if the cheapest price seen after today is below the current price, 0 otherwise.

The USD saving is not a regressor. It is an expected value: `P(drop) × mean relative drop × current price`.
One problem, one target, three algorithms compared.

## Structure

```text
final-project/
├── AGENTS.md              # project context and decisions
├── README.md              # this file
├── requirements.txt
├── flights-dataset/       # raw data (Clean_Dataset.csv)
├── src/
│   ├── config.py          # paths, currency, keys, features, decision constants
│   ├── data.py            # load, keep Economy, INR -> USD
│   ├── features.py        # time target + route price context + encoding
│   ├── models.py          # split, 3 classifiers, tuning, savings
│   ├── evaluate.py        # metrics, ROC, confusion matrix, USD error
│   └── recommend.py       # "buy now / wait"
└── notebooks/
    ├── 01-eda-and-cleaning.ipynb
    ├── 02-feature-engineering.ipynb
    ├── 03-modeling.ipynb
    └── 04-expedia-transfer-check.ipynb
```

## Environment (`.venv`)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> On macOS/Linux activate with `source .venv/bin/activate`; on Windows `.venv\Scripts\activate`.

## How to run

```bash
source .venv/bin/activate
jupyter lab            # open notebooks/
```

The notebooks run top to bottom and call the modules in `src/`.

## Design decisions (summary)

- **Data:** `Clean_Dataset.csv`, **Economy only** (~206k rows); Business is dropped.
- **Currency:** prices are in **INR** and become **USD** with `INR_PER_USD` (≈76 ₹/$, Feb–Mar 2022).
- **Time without a date:** use `days_left` (1–49). Rows with no future price are dropped.
- **Same flight:** `flight + source_city + destination_city + departure_time + arrival_time`.
- **Target:** `price_drops`. `future_min_price` and `max_savings` only build the label and the USD estimate.
- **Models:** `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier` (`class_weight="balanced"`).
- **Tuning:** a small manual loop over three settings per model, with `GroupKFold(3)`, chosen by ROC-AUC.
- **Split:** by **whole flight** (`GroupShuffleSplit`), never by row, to avoid future-price leakage.
- **Route context:** fitted on the **train** split only.
- **Saving in USD:** expected value = `P(drop) × mean relative drop × price`, scored with MAE in USD.
- **Calibration:** `class_weight="balanced"` reweights the prior to 50/50, so probabilities are
  **not calibrated** to the ~34 % base rate. The threshold, the price level and the USD estimate
  are consistent with each other, but they are not a true posterior.
- **Scope:** only routes and flights the data observed (≤ 49 days). Unknown inputs raise `ValueError`.

## Evaluation

| What | Where | Metric |
| --- | --- | --- |
| Classifiers | `evaluate.model_metrics` | accuracy, F1, ROC-AUC |
| Baselines | `evaluate.metrics_from_proba` | same three metrics |
| USD saving | `evaluate.savings_metrics` | MAE in USD |
| Plots | `evaluate.plot_roc_curves`, `plot_confusion_matrix` | ROC + confusion |

## Limitations and future work

- The data is from **India** (Feb–Mar 2022, 30 routes). The model does not see other markets or seasons.
- No seasonality information (holidays, vacations).
- The currency conversion uses a fixed approximate rate.
- The 29 GB Expedia dataset is not used (its per-itinerary time panel is too thin); porting the
  model to the US market without retraining is future work.
