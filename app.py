import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "agent"))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from stock_agent import StockTrendAgent

st.set_page_config(page_title="Stock Trend Prediction Agent", page_icon="📈", layout="wide")

PAGE_STYLE = """
<style>
.stApp {
    background: linear-gradient(180deg, #f7f9fc 0%, #ffffff 100%);
}
section.main > div { padding-top: 1rem; }
[data-testid='stSidebar'] {
    background: #f4f7fb;
    border-right: 1px solid rgba(0, 0, 0, 0.08);
}
.stMarkdown > div > h1 {
    color: #0b2c4d;
}
.card {
    background: white;
    border-radius: 16px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    padding: 1.35rem;
}
</style>
"""

@st.cache_resource
def load_agent():
    return StockTrendAgent()

@st.cache_data
def load_data():
    df = pd.read_csv("data/processed_features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df

agent = load_agent()
df = load_data()

st.markdown(PAGE_STYLE, unsafe_allow_html=True)

st.title("📈 Stock Market Trend Prediction Agent")
st.markdown("#### NIFTY 50 · 5-day-ahead direction prediction with explainable indicator analysis")

with st.sidebar:
    st.header("Pick a trading day")
    idx = st.slider("Row index (chronological)", 0, len(df) - 1, len(df) - 1)
    row = df.iloc[idx]
    st.markdown("---")
    st.write(f"**Date:** {row['Date'].date()}")
    st.write(f"**Close price:** ₹{row['Close']:.2f}")
    st.write(f"**Trading day index:** {idx}")
    st.markdown("---")

    st.metric("Model", agent.meta["best_model"])
    st.metric("Test Accuracy", f"{agent.meta['test_accuracy']*100:.1f}%")
    st.markdown("---")
    st.caption("Use the slider to explore different dates and see the model's signal, confidence, and indicator reasoning.")

result = agent.analyze(row, date_label=str(row["Date"].date()))

main_col, sidebar_col = st.columns([3, 1], gap="large")
with main_col:
    with st.container():
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Price chart + short-term trend")
        window = df.iloc[max(0, idx - 60): idx + 1]
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=window["Date"], open=window["Open"], high=window["High"],
            low=window["Low"], close=window["Close"], name="NIFTY 50"
        ))
        fig.add_trace(go.Scatter(x=window["Date"], y=window["SMA_20"], name="SMA 20", line=dict(color="#ff8c00", width=2)))
        fig.update_layout(
            height=460,
            margin=dict(l=0, r=0, t=30, b=0),
            xaxis_rangeslider_visible=False,
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with st.container():
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Indicator overview")
        indicators = row[["RSI_14", "MACD_diff", "Close_to_SMA20", "ATR_14", "BB_width", "Stoch_K", "Stoch_D"]].rename({
            "RSI_14": "RSI (14)",
            "MACD_diff": "MACD histogram",
            "Close_to_SMA20": "Close vs SMA20",
            "ATR_14": "ATR (14)",
            "BB_width": "BB width",
            "Stoch_K": "Stoch %K",
            "Stoch_D": "Stoch %D"
        })
        st.dataframe(indicators.to_frame().T.style.format({
            "RSI (14)": "{:.1f}",
            "MACD histogram": "{:.3f}",
            "Close vs SMA20": "{:.2%}",
            "ATR (14)": "{:.2f}",
            "BB width": "{:.2f}",
            "Stoch %K": "{:.2f}",
            "Stoch %D": "{:.2f}"
        }), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with st.container():
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Model comparison")
        model_results = pd.DataFrame.from_dict(agent.meta["all_results"], orient="index", columns=["Accuracy"]).reset_index()
        model_results.columns = ["Model", "Accuracy"]
        model_results["Accuracy %"] = model_results["Accuracy"] * 100
        bar = px.bar(model_results, x="Model", y="Accuracy %", text="Accuracy %", color="Model", color_discrete_sequence=px.colors.qualitative.Dark24)
        bar.update_layout(showlegend=False, margin=dict(l=0, r=0, t=30, b=0), height=360, template="plotly_white")
        bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

with sidebar_col:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Signal summary")
    direction_emoji = "🟢" if result["prediction"] == "UP" else "🔴"
    st.markdown(f"### {direction_emoji} {result['prediction']} — {result['signal_strength']}")
    st.metric("Confidence", f"{result['confidence']}%")
    st.write(result["recommendation"])
    st.markdown("---")
    st.markdown("**Reasoning highlights**")
    for note in result["reasoning"]:
        st.write(f"- {note}")
    st.markdown("---")
    st.caption(result["disclaimer"])
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
more_col1, more_col2 = st.columns(2)
with more_col1:
    st.subheader("Selected day details")
    st.write(row[["Date", "Open", "High", "Low", "Close", "Volume", "Turnover", "Target"]].to_frame())
with more_col2:
    st.subheader("How to use")
    st.write("- Slide the row index to review a specific trading day and see the model recommendation.")
    st.write("- The model predicts whether NIFTY 50 is expected to move up or down over the next 5 trading sessions.")
    st.write("- Use the indicator summary and reasoning notes to understand the signal strength.")
    st.info("This interface is educational only; not investment advice.")
