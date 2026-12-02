import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

df = pd.read_csv("segmented_customers.csv")

st.set_page_config(page_title="Customer Segmentation", page_icon="logo.png", layout="wide")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #111827, #312E81, #1E3A8A);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
div[data-testid="stMetric"] {
    background: #252D50;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #6366F1;
}
div.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #2563EB);
    color: white;
    border: none;
    border-radius: 10px;
    width: 100%;
    height: 45px;
    font-weight: bold;
}
div.stButton > button:hover {
    background: #4F46E5;
    color: white;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("🛍️ Customer Segmentation")
    st.image('logo.png', width = 180)
    st.write("K-Means Clustering")
    st.write("---")

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

st.title("Customer Segmentation Dashboard")
st.write("Analyze customer income and spending behaviour.")

st.write("---")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Clusters", model.n_clusters)

with col2:
    st.metric("Model", "K-Means")

st.write("### 👤 Enter Customer Details")

with st.container(border=True):

    col1, col2 = st.columns(2)

    with col1:
        Annual_Income = st.number_input("💰 Annual Income (k$)", min_value=0.0, max_value=200.0, value=50.0)

    with col2:
        Spending_Score = st.number_input("🛒 Spending Score", min_value=1.0, max_value=100.0, value=50.0)

new_data = pd.DataFrame({
    "Annual Income (k$)": [Annual_Income],
    "Spending Score (1-100)": [Spending_Score]
})

st.write("---")

# predictions

if st.button("✨ Predict Customer Segment"):

    scaled_data = scaler.transform(new_data)
    prediction = model.predict(scaled_data)[0]

    st.success(f"Customer belongs to Cluster {prediction}")

    # prediction plot

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(data=df, x="Annual Income (k$)", y="Spending Score (1-100)", hue="Cluster", palette="rainbow", ax=ax)

    ax.scatter(Annual_Income, Spending_Score, color="red", marker="*", s=300, label="New Customer")

    ax.set_title(f"Customer Prediction - Cluster {prediction}")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score")

    ax.legend()

    st.pyplot(fig)