# ¿Comprar hoy o esperar? — Flight Price Prediction

Sistema que, dado un vuelo concreto, recomienda si **comprar hoy o esperar**. Devuelve tres cosas:

1. La **probabilidad (%)** de que el precio baje antes de la salida.
2. Si el precio actual está **bajo, normal o alto** frente al histórico de su ruta.
3. El **ahorro estimado en USD** si decides esperar.

Proyecto final de **DATA-310 Machine Learning (Fall 2026)**.

## Problema

**Clasificación binaria.** La variable objetivo es `bajara_precio`:

> 1 si el precio mínimo observado después de hoy es menor que el precio actual, 0 si no.

El ahorro en dólares **no se regresa**: se estima empíricamente a partir de la
probabilidad predicha (ver *Decisiones de diseño*). Un solo problema, un solo target,
tres algoritmos comparados.

## Estructura

```text
final-project/
├── AGENTS.md              # instrucciones para agentes / contexto del proyecto
├── README.md              # este archivo
├── requirements.txt
├── flights-dataset/       # datos crudos (Clean_Dataset.csv)
├── src/
│   ├── config.py          # rutas, divisa, features, umbrales
│   ├── data.py            # carga, filtro Economy y conversión INR→USD
│   ├── features.py        # targets temporales + PriceContext (contexto de ruta)
│   ├── models.py          # split por vuelo + 3 clasificadores + selección del mejor
│   ├── evaluate.py        # métricas de clasificación, MAE del ahorro, ROC y confusión
│   ├── savings.py         # SavingsEstimator (USD por tramo de probabilidad)
│   └── recommend.py       # salida "comprar hoy / esperar"
└── notebooks/
    ├── 01-eda-and-cleaning.ipynb
    ├── 02-feature-engineering.ipynb
    └── 03-modeling.ipynb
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
source .venv/bin/activate
jupyter lab            # abre notebooks/ en el navegador
```

Los notebooks se ejecutan de arriba a abajo y llaman a los módulos de `src/`.

## Decisiones de diseño (resumen)

- **Datos:** `Clean_Dataset.csv`, solo **Economy** (~206k filas); Business se descarta.
- **Divisa:** precios originales en **INR**, convertidos a **USD** con `INR_PER_USD`
  (≈76 ₹/$ para feb–mar 2022; ajustable en `src/config.py`).
- **Tiempo sin `date`:** se usa `days_left` (1–49), que codifica el orden temporal.
  Se eliminan las filas sin futuro observable (la última observación de cada serie).
- **Mismo vuelo:** `flight + source_city + destination_city + departure_time + arrival_time`.
  No basta `flight` solo: un mismo número vuela varias rutas.
- **Target:** `bajara_precio` (único objetivo del modelo). `precio_min_futuro` y
  `ahorro_maximo` solo construyen la etiqueta y alimentan el estimador de ahorro.
- **Modelos:** `LogisticRegression`, `DecisionTreeClassifier` y `RandomForestClassifier`
  (`class_weight='balanced'`). Métricas líder: **ROC-AUC y F1**. La accuracy sola engaña:
  el target está desbalanceado (~34/66).
- **Ahorro en USD sin regresor:** `SavingsEstimator` guarda la **media del ahorro
  observado** en cada tramo de probabilidad —un ahorro esperado que ya pondera los casos
  en que el precio no baja—, ajustada con probabilidades *out-of-fold* (CV agrupada por
  vuelo). Se evalúa con **MAE en USD** y se reporta 0 cuando la decisión es comprar hoy.
- **Calibración:** `class_weight='balanced'` reajusta el prior a 50/50, así que una
  probabilidad de 0,5 **no** equivale a la tasa base del 34 %. El estimador de ahorro se
  ajusta sobre esas mismas probabilidades (out-of-fold), de modo que el umbral y el ahorro
  son coherentes entre sí, pero no deben interpretarse como probabilidades calibradas.
- **Baselines obligatorios:** "nunca baja" (accuracy = 66 %) y "baja si el precio está
  sobre la mediana de la ruta". Si el modelo no los supera, no aporta.
- **Split:** por **vuelo completo** (`GroupShuffleSplit`), nunca aleatorio por fila, para
  evitar filtración de precios futuros al entrenamiento.
- **Contexto de ruta sin filtración:** `PriceContext` se ajusta **solo con el train**; el
  percentil y los cuartiles de test salen de la distribución de train.
- **Alcance declarado:** el sistema responde únicamente sobre rutas observadas y vuelos a
  **≤ 49 días**. Para una ruta desconocida o un horizonte mayor lanza `ValueError` en vez
  de inventar una probabilidad.
- **Tuning:** `RandomizedSearchCV` con 3 folds **agrupadas por vuelo** (`GroupKFold`), no
  GridSearch sobre 200k filas. El mejor modelo se elige por ROC-AUC de validación, nunca por
  el test.

## Evaluación

| Qué | Dónde | Métrica |
| --- | --- | --- |
| Clasificadores | `evaluate.classification_metrics` | accuracy, F1, ROC-AUC |
| Baselines | `evaluate.metrics_from_proba` | mismas tres métricas |
| Ahorro estimado | `evaluate.savings_metrics` | MAE en USD |
| Visuales | `evaluate.plot_roc_curves`, `plot_confusion_matrix` | ROC y matriz de confusión |

## Limitaciones y trabajo futuro

- Los datos son de **vuelos de India** (feb–mar 2022, 30 rutas); el modelo no ve otra
  economía ni otra temporada, y por diseño se niega a predecir fuera de ese alcance.
- No hay información de **estacionalidad** (Navidad, festivos, vacaciones).
- La conversión de divisa usa un tipo fijo aproximado, no la cotización del día.
- El dataset de Expedia (`flight-prices-dataset-expedia/`, 29 GB, 82 M filas) queda como
  **prueba de portabilidad pendiente**: entrenar con features relativas en India y evaluar
  sin reentrenar en EE. UU. permitiría medir si el patrón de bajadas es universal.
  No se usa en el modelo entregado porque su panel temporal por itinerario es muy fino
  (mediana de 1 observación por `legId`).
