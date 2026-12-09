import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Gold Price Predictor", page_icon="🥇", layout="centered")

st.title("🥇 Gold Price Prediction")
st.markdown("**Applied Machine Learning Mini Project** — XGBoost Model")
st.markdown("---")

st.sidebar.header("📥 Input Market Features")
st.sidebar.markdown("Adjust the values below to predict the gold price (GLD ETF).")

SPX      = st.sidebar.number_input("S&P 500 Index (SPX)",         min_value=500.0,  max_value=5000.0, value=2000.0, step=10.0)
USO      = st.sidebar.number_input("Oil ETF Price (USO)",          min_value=5.0,    max_value=150.0,  value=35.0,   step=0.5)
SLV      = st.sidebar.number_input("Silver ETF Price (SLV)",       min_value=5.0,    max_value=60.0,   value=15.0,   step=0.1)
EURUSD   = st.sidebar.number_input("EUR/USD Exchange Rate",        min_value=1.00,   max_value=1.70,   value=1.25,   step=0.01)
GLD_Lag1 = st.sidebar.number_input("Gold Price Yesterday (Lag1)",  min_value=50.0,   max_value=220.0,  value=120.0,  step=0.5)
GLD_Lag2 = st.sidebar.number_input("Gold Price 2 Days Ago (Lag2)", min_value=50.0,   max_value=220.0,  value=119.5,  step=0.5)
GLD_MA7  = st.sidebar.number_input("Gold 7-Day Moving Avg",        min_value=50.0,   max_value=220.0,  value=119.0,  step=0.5)
GLD_MA30 = st.sidebar.number_input("Gold 30-Day Moving Avg",       min_value=50.0,   max_value=220.0,  value=118.0,  step=0.5)
GLD_VOL  = st.sidebar.number_input("Gold 7-Day Volatility",        min_value=0.0,    max_value=10.0,   value=1.5,    step=0.1)

if st.sidebar.button("🔮 Predict Gold Price", use_container_width=True):
    SPX_Return        = 0.0
    USO_Return        = 0.0
    SLV_Return        = 0.0
    Gold_Silver_Ratio = (GLD_Lag1 / SLV) if SLV != 0 else 0
    SLV_USO_Ratio     = (SLV / USO) if USO != 0 else 0

    features = np.array([[
        SPX, USO, SLV, EURUSD,
        SPX_Return, USO_Return, SLV_Return,
        Gold_Silver_Ratio, SLV_USO_Ratio,
        GLD_Lag1, GLD_Lag2,
        GLD_MA7, GLD_MA30, GLD_VOL
    ]])

    try:
        model       = joblib.load("xgb_gold_model.pkl")
        scaler      = joblib.load("scaler.pkl")
        features_sc = scaler.transform(features)
        prediction  = model.predict(features_sc)[0]

        st.success(f"### Predicted Gold Price (GLD): **${prediction:.2f}**")

        col1, col2, col3 = st.columns(3)
        col1.metric("SPX", f"{SPX:.0f}")
        col2.metric("SLV", f"${SLV:.2f}")
        col3.metric("EUR/USD", f"{EURUSD:.3f}")

        if prediction > GLD_MA30:
            st.info("📈 Predicted price is **above** the 30-day MA — bullish signal.")
        else:
            st.warning("📉 Predicted price is **below** the 30-day MA — bearish signal.")

    except FileNotFoundError:
        st.error("⚠️ Model files not found. Run the notebook first to train and save the model.")

st.markdown("---")
st.markdown("""
**Model Details**
- Algorithm: XGBoost Regressor (hyperparameter tuning via GridSearchCV + TimeSeriesSplit)
- Features: SPX, USO, SLV, EUR/USD + engineered features (lagged prices, ratios, moving averages, volatility)
- Evaluation: R² = 0.98, MAE = $0.51 on test data
- Dataset: Gold Price ETF data (2008–present), 2,290 records
""")