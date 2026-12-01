# ¿Comprar hoy o esperar? — Flight Price Prediction

Sistema que, dado un vuelo concreto, recomienda si **comprar hoy o esperar**. Devuelve tres cosas:

1. La **probabilidad (%)** de que el precio baje antes de la salida.
2. Si el precio actual está **bajo, normal o alto** frente al histórico de su ruta.
3. El **ahorro máximo estimado en USD** si decides esperar.

Proyecto final de **DATA-310 Machine Learning (Fall 2026)**.

## Estructura

```text
final-project/
├── AGENTS.md              # instrucciones para agentes / contexto del proyecto
├── README.md              # este archivo
├── requirements.txt
├── pytest.ini
├── flights-dataset/       # datos crudos (Clean_Dataset.csv)
├── src/
│   ├── config.py          # rutas, divisa, features y claves de agrupación
│   ├── data.py            # carga, filtro Economy y conversión INR→USD
│   ├── features.py        # targets temporales + contexto de precio por ruta
│   ├── models.py          # split por vuelo, 3 clasificadores + 1 regresor
│   ├── evaluate.py        # métricas y gráficas (ROC, matriz de confusión)
│   └── recommend.py       # salida "comprar hoy / esperar"
├── notebooks/
│   ├── 01-eda-and-cleaning.ipynb
│   ├── 02-feature-engineering.ipynb
│   └── 03-modeling.ipynb
└── tests/                 # pruebas de la lógica pura
```

## Entorno (`.venv`)

Todo se ejecuta dentro de un entorno virtual local:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> En macOS/Linux la activación es `source .venv/bin/activate`; en Windows `.venv\Scripts\activate`.

## Cómo ejecutar

```bash
# 1. Pruebas de la lógica de datos/features/split
source .venv/bin/activate
python -m pytest

# 2. Notebooks (Jupyter)
jupyter lab            # abre notebooks/ en el navegador
```

Los notebooks se ejecutan de arriba a abajo y llaman a los módulos de `src/`.

## Decisiones de diseño (resumen)

- **Datos:** `Clean_Dataset.csv`, solo **Economy** (~206k filas); Business se descarta.
- **Divisa:** precios originales en **INR**, convertidos a **USD** con `INR_PER_USD`
  (≈76 ₹/$ para feb–mar 2022; ajustable en `src/config.py`).
- **Tiempo sin `date`:** se usa `days_left` (1–49), que codifica el orden temporal.
  Se eliminan las filas sin futuro observable (la última observación de cada serie,
  incluida `days_left == 1`).
- **Mismo vuelo:** `flight + source_city + destination_city + departure_time + arrival_time`.
  No basta `flight` solo: un mismo número vuela varias rutas.
- **Targets:** `bajara_precio` (bajada > 0), `precio_min_futuro` (objetivo del regresor),
  `ahorro_maximo` = precio actual − mínimo futuro.
- **Modelos:** `LogisticRegression`, `DecisionTreeClassifier` y `RandomForestClassifier`
  (clasificación) + `RandomForestRegressor` (regresión). Métricas líder: **ROC-AUC y F1**
  (clasificación) y **RMSE/MAE** (regresión).
- **Split:** por **vuelo completo** (`GroupShuffleSplit`), nunca aleatorio por fila, para
  evitar filtración de precios futuros al entrenamiento.
- **Tuning:** `RandomizedSearchCV`, 3 folds.

## Limitaciones y trabajo futuro

- Los datos son de **vuelos de India** (feb–mar 2022); la generalización a otros mercados
  se puede probar con el dataset de Expedia como *holdout*.
- No hay información de **estacionalidad** (Navidad, festivos, vacaciones); podría añadirse
  con fuentes externas.
- La conversión de divisa usa un tipo fijo aproximado, no la cotización del día.
