# Flight-price recommendation project

This project predicts whether a flight price may drop and gives a simple buy-now-or-wait recommendation.

## Before you start

The main dataset must be at `flights-dataset/Clean_Dataset.csv`.

Create the virtual environment and install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Run the notebooks

Start Jupyter Lab from the project folder:

```bash
source .venv/bin/activate
jupyter lab
```

Open the `notebooks/` folder and run the notebooks from top to bottom:

1. `01-eda-and-cleaning.ipynb` loads the data, keeps Economy flights, converts prices to USD and explores the data.
2. `02-feature-engineering.ipynb` builds the price-drop label and model features.
3. `03-modeling.ipynb` trains and compares the classifiers, then evaluates the recommendations.
4. `04-expedia-transfer-check.ipynb` is optional. It checks the India model on Expedia data without retraining it on Expedia.

The notebooks use the code in `src/`. The Expedia check needs `flight-prices-dataset-expedia/itineraries.csv`, a file of about 29 GiB. The notebook reads it row by row and keeps a repeatable sample, but it still has to scan the full file, so this step can take a long time.
