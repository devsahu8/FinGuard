import streamlit as st, pandas as pd, joblib, numpy as np, plotly.express as px

st.set_page_config(page_title="FinGuard AI", layout="wide")
st.title("💰 FinGuard AI — Financial Fraud Detector")

st.sidebar.header("About")
st.sidebar.write("Upload transactions → AI flags suspicious ones.")
st.sidebar.write("Model: Isolation Forest")
st.sidebar.write("Team FinGuard")

@st.cache_resource
def load_model():
    return joblib.load("../model/fraud_model.pkl")

model = load_model()

uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
use_sample = st.checkbox("Use sample dataset (data/creditcard.csv)")

if uploaded is None and not use_sample:
    st.info("Upload a CSV or use the sample dataset to run the demo.")
else:
    df = pd.read_csv(uploaded) if uploaded else pd.read_csv("../data/creditcard.csv")
    st.subheader("Preview")
    st.dataframe(df.head())

    X = df.drop(columns=['Class']) if 'Class' in df.columns else df.copy()
    preds = model.predict(X)
    df['Fraud_Prediction'] = np.where(preds == -1, 1, 0)

    total, frauds = len(df), int(df['Fraud_Prediction'].sum())
    st.metric("Total transactions", total)
    st.metric("Flagged as fraud", frauds)

    fig = px.histogram(df, x="Amount", color="Fraud_Prediction", nbins=50,
                       title="Amount distribution by prediction")
    st.plotly_chart(fig, use_container_width=True)

    flagged = df[df['Fraud_Prediction']==1]
    st.subheader("🚨 Flagged transactions")
    st.dataframe(flagged.head(20))

    if not flagged.empty:
        st.download_button("Download flagged CSV",
                           flagged.to_csv(index=False),
                           file_name="flagged.csv", mime="text/csv")
