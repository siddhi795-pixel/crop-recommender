
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

st.title("🌾 Smart Crop Recommender System")

# Load dataset
df = pd.read_csv("Crop_recommendation.csv")

# Features & target
X = df[['N','P','K','temperature','humidity','ph','rainfall']]
y = df['label']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Sidebar for user input
st.sidebar.header("Enter your farm/garden details")
N = st.sidebar.slider("Nitrogen (N)", 0, 140, 50)
P = st.sidebar.slider("Phosphorus (P)", 5, 145, 50)
K = st.sidebar.slider("Potassium (K)", 5, 205, 50)
temperature = st.sidebar.slider("Temperature (°C)", 8, 45, 25)
humidity = st.sidebar.slider("Humidity (%)", 10, 100, 70)
ph = st.sidebar.slider("Soil pH", 3.5, 10.0, 6.5)
rainfall = st.sidebar.slider("Rainfall (mm)", 20, 300, 100)

# Prediction
input_data = [[N,P,K,temperature,humidity,ph,rainfall]]
prediction = model.predict(input_data)

st.subheader("Recommended Crop 🌱")
st.success(prediction[0])
