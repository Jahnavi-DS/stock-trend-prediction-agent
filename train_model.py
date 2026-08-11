"""
Stock Market Trend Prediction — Training Pipeline
Dataset: NIFTY 50 Index daily OHLCV (2015-2019), real NSE data.
Task: Predict next-day trend (Up=1 / Down=0) using technical indicators.
"""
import pandas as pd
import numpy as np
import ta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import json

RAW_PATH = "data/nifty50_index.csv"
PROCESSED_PATH = "data/processed_features.csv"

def load_and_clean():
    df = pd.read_csv(RAW_PATH)
    df.columns = [c.strip() for c in df.columns]
    df.rename(columns={
        "Shares Traded": "Volume",
        "Turnover (Rs. Cr)": "Turnover"
    }, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%b-%y")
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    return df

def engineer_features(df):
    df = df.copy()

    # Trend indicators
    df["SMA_10"] = ta.trend.sma_indicator(df["Close"], window=10)
    df["SMA_20"] = ta.trend.sma_indicator(df["Close"], window=20)
    df["EMA_10"] = ta.trend.ema_indicator(df["Close"], window=10)
    df["EMA_20"] = ta.trend.ema_indicator(df["Close"], window=20)
    macd = ta.trend.MACD(df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_diff"] = macd.macd_diff()

    # Momentum indicators
    df["RSI_14"] = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()
    stoch = ta.momentum.StochasticOscillator(df["High"], df["Low"], df["Close"])
    df["Stoch_K"] = stoch.stoch()
    df["Stoch_D"] = stoch.stoch_signal()
    df["ROC_10"] = ta.momentum.ROCIndicator(df["Close"], window=10).roc()

    # Volatility indicators
    bb = ta.volatility.BollingerBands(df["Close"], window=20)
    df["BB_high"] = bb.bollinger_hband()
    df["BB_low"] = bb.bollinger_lband()
    df["BB_width"] = bb.bollinger_wband()
    df["ATR_14"] = ta.volatility.AverageTrueRange(df["High"], df["Low"], df["Close"], window=14).average_true_range()

    # Volume indicators
    df["Volume_change"] = df["Volume"].pct_change()
    df["Volume_SMA_10"] = df["Volume"].rolling(10).mean()

    # Price-based features
    df["Daily_return"] = df["Close"].pct_change()
    df["High_Low_pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["Close_Open_pct"] = (df["Close"] - df["Open"]) / df["Open"]
    df["Close_to_SMA20"] = (df["Close"] - df["SMA_20"]) / df["SMA_20"]

    # Lag features (past returns)
    for lag in [1, 2, 3, 5]:
        df[f"Return_lag_{lag}"] = df["Daily_return"].shift(lag)

    # Target: close 5 trading days ahead higher than today's close -> 1 (Up), else 0 (Down)
    HORIZON = 5
    df["Target"] = (df["Close"].shift(-HORIZON) > df["Close"]).astype(int)

    df = df.dropna().reset_index(drop=True)
    return df

FEATURE_COLS = [
    "SMA_10", "SMA_20", "EMA_10", "EMA_20", "MACD", "MACD_signal", "MACD_diff",
    "RSI_14", "Stoch_K", "Stoch_D", "ROC_10",
    "BB_high", "BB_low", "BB_width", "ATR_14",
    "Volume_change", "Volume_SMA_10",
    "Daily_return", "High_Low_pct", "Close_Open_pct", "Close_to_SMA20",
    "Return_lag_1", "Return_lag_2", "Return_lag_3", "Return_lag_5",
]

def main():
    print("Loading raw NIFTY 50 data...")
    df = load_and_clean()
    print(f"Rows: {len(df)}, Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

    print("Engineering technical indicator features...")
    df_feat = engineer_features(df)
    df_feat.to_csv(PROCESSED_PATH, index=False)
    print(f"Feature rows after dropna: {len(df_feat)}")
    print(f"Target distribution:\n{df_feat['Target'].value_counts(normalize=True)}")

    X = df_feat[FEATURE_COLS]
    y = df_feat["Target"]

    # Time-series aware split: no shuffling, last 20% as test
    split_idx = int(len(df_feat) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    print(f"Train: {len(X_train)} rows, Test: {len(X_test)} rows")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                  random_state=42, eval_metric="logloss"),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    }

    results = {}
    best_name, best_model, best_acc = None, None, -1

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        print(f"\n{name} — Test Accuracy: {acc:.4f}")
        print(classification_report(y_test, preds, target_names=["Down", "Up"]))
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print(f"\n=== Best model: {best_name} ({best_acc:.4f}) ===")

    # Save best model + scaler + metadata
    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    with open("models/metadata.json", "w") as f:
        json.dump({
            "best_model": best_name,
            "test_accuracy": best_acc,
            "all_results": results,
            "feature_cols": FEATURE_COLS,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }, f, indent=2)

    cm = confusion_matrix(y_test, best_model.predict(X_test_scaled))
    print("Confusion matrix:\n", cm)
    print("\nSaved: models/best_model.pkl, models/scaler.pkl, models/metadata.json")

if __name__ == "__main__":
    main()
