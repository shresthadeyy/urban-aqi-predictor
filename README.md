# Urban Air Quality Index (AQI) Predictor

An end-to-end Machine Learning and interactive analytics web application designed to estimate urban Air Quality Index (AQI) levels from particulate matter, gaseous pollutants, and meteorological parameters.

## Problem & Methodology
Urban air pollution involves non-linear interactions between particulate concentrations ($PM_{2.5}$, $PM_{10}$), trace gases ($NO_2$, $SO_2$, $CO$), and atmospheric humidity. This project compares a baseline linear model against an ensemble tree model on multi-parameter sensor records ($n = 2,000$):

* **Linear Regression (Baseline):** MAE = `9.27`, $R^2$ = `0.9741`
* **Random Forest Regressor (100 estimators):** MAE = `12.46`, $R^2$ = `0.9534`

## Features
* **Automated Data Pipeline (`train_model.py`):** Generates structured multi-pollutant sensor records, splits train/test sets (80/20), benchmarks regression models, and serializes the trained model (`aqi_model.pkl`).
* **Interactive Inference Dashboard (`app.py`):** Built with Streamlit to provide real-time AQI predictions, CPCB severity categorization (*Good* to *Severe*), and feature importance visualization.

## How to Run Locally
```bash
pip install pandas numpy scikit-learn matplotlib streamlit
python train_model.py
streamlit run app.py