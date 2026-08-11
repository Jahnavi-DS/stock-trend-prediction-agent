"""
Stock Trend Prediction Agent
Wraps the trained ML model with rule-based interpretation of technical
indicators, so the output is an explainable recommendation, not just a
raw class label.
"""
import json
import joblib
import pandas as pd
import numpy as np

MODEL_PATH = "models/best_model.pkl"
SCALER_PATH = "models/scaler.pkl"
META_PATH = "models/metadata.json"


class StockTrendAgent:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        with open(META_PATH) as f:
            self.meta = json.load(f)
        self.feature_cols = self.meta["feature_cols"]

    def _predict(self, row: pd.Series):
        X = row[self.feature_cols].values.reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        pred = self.model.predict(X_scaled)[0]
        proba = self.model.predict_proba(X_scaled)[0]
        confidence = proba[pred]
        return int(pred), float(confidence)

    def _interpret_indicators(self, row: pd.Series):
        """Rule-based read of key technical indicators — the 'agent reasoning' layer."""
        notes = []

        rsi = row["RSI_14"]
        if rsi >= 70:
            notes.append(f"RSI is {rsi:.1f} — overbought zone, pullback risk.")
        elif rsi <= 30:
            notes.append(f"RSI is {rsi:.1f} — oversold zone, bounce potential.")
        else:
            notes.append(f"RSI is {rsi:.1f} — neutral momentum.")

        if row["MACD_diff"] > 0:
            notes.append("MACD histogram positive — bullish momentum building.")
        else:
            notes.append("MACD histogram negative — bearish momentum building.")

        if row["Close_to_SMA20"] > 0:
            notes.append(f"Price is {row['Close_to_SMA20']*100:.2f}% above its 20-day average — short-term uptrend.")
        else:
            notes.append(f"Price is {abs(row['Close_to_SMA20'])*100:.2f}% below its 20-day average — short-term downtrend.")

        return notes

    def analyze(self, row: pd.Series, date_label: str = ""):
        pred, confidence = self._predict(row)
        direction = "UP" if pred == 1 else "DOWN"
        notes = self._interpret_indicators(row)

        if confidence >= 0.65:
            strength = "Strong"
        elif confidence >= 0.55:
            strength = "Moderate"
        else:
            strength = "Weak"

        recommendation = self._recommend(direction, strength)

        return {
            "date": date_label,
            "prediction": direction,
            "confidence": round(confidence * 100, 1),
            "signal_strength": strength,
            "reasoning": notes,
            "recommendation": recommendation,
            "model_used": self.meta["best_model"],
            "disclaimer": (
                "This is a statistical model output for educational purposes, "
                "not financial advice. 5-day-ahead index direction prediction "
                f"has ~{self.meta['test_accuracy']*100:.0f}% historical test accuracy — "
                "meaningfully better than a coin flip, but far from certain."
            ),
        }

    def _recommend(self, direction, strength):
        if strength == "Weak":
            return "Signal is weak — consider staying neutral or waiting for confirmation."
        if direction == "UP" and strength == "Strong":
            return "Model leans bullish with good confidence over the next 5 sessions."
        if direction == "UP" and strength == "Moderate":
            return "Mild bullish lean — worth monitoring, not a strong signal alone."
        if direction == "DOWN" and strength == "Strong":
            return "Model leans bearish with good confidence over the next 5 sessions."
        return "Mild bearish lean — worth monitoring, not a strong signal alone."
