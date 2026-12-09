# Gold Price Predictor — XGBoost & SVR with Streamlit

Predicts the GLD ETF closing price from correlated financial market indicators using two regression models compared head-to-head.

![Streamlit App](docs/screenshots/app_prediction.png)

## Problem / What it does

Gold prices are highly correlated with equities, oil, silver, and currency markets. This project engineers lag-based and ratio features from those markets, trains an XGBoost regressor and an SVR with time-series cross-validation, and exposes the best model as an interactive Streamlit dashboard where you can tune inputs and see a live prediction.

## Tech Stack

| Layer | Tools |
|---|---|
| Models | XGBoost (GridSearchCV + TimeSeriesSplit), SVR |
| Feature engineering | Lag prices, moving averages, volatility, cross-asset ratios |
| App | Streamlit |
| Data | GLD, SPX, USO, SLV, EUR/USD (Yahoo Finance, 2008–present) |
| Libraries | scikit-learn, xgboost, pandas, numpy, joblib |

## Key Results

Evaluated on a held-out test set (20%, time-ordered split, 426 samples):

| Model | Test R² | RMSE | MAE |
|---|---|---|---|
| **XGBoost** | **0.98** | **$0.69** | **$0.51** |
| SVR | 0.80 | $2.20 | $1.68 |

XGBoost's strongest predictors: lagged gold price (GLD_Lag1), silver (SLV), and EUR/USD exchange rate.

![Model Evaluation](docs/screenshots/model_evaluation.png)
![Feature Importance](docs/screenshots/feature_importance.png)

## How to Run

```bash
# 1. Clone
git clone https://github.com/Ehab-en/gold-price-predictor.git
cd gold-price-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (downloads data, saves .pkl files)
jupyter nbconvert --to notebook --execute gold_prediction.ipynb

# 4. Launch the app
streamlit run app.py
```

> Model files (`*.pkl`) and the dataset CSV are not committed — run the notebook once to generate them.

## Project Structure

```
gold_prediction.ipynb   # data loading → feature engineering → training → evaluation
app.py                  # Streamlit web app
requirements.txt
docs/screenshots/       # plots and app screenshots
```
