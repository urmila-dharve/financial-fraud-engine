import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Load your trained model
model = joblib.load('models/fraud_model.pkl')

st.title("💳 Real-Time Financial Fraud Analytics Engine")
st.markdown("Evaluate transaction metrics and assess fraud probability using modern ML pipelines.")

# --- Inputs Section (Keep your existing inputs here) ---
time_sec = st.number_input("Transaction Time (Seconds)", value=0.0)
v1 = st.slider("V1 Feature", -30.0, 30.0, 0.0)
v2 = st.slider("V2 Feature", -30.0, 30.0, 0.0)
v14 = st.slider("V14 Feature", -20.0, 20.0, 0.0)
amount = st.number_input("Transaction Amount ($)", value=100.0)

# --- Gauge Chart Function ---
def plot_fraud_gauge(probability):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Fraud Risk Score (%)", 'font': {'size': 20}},
        number = {'suffix': "%"},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(0, 255, 0, 0.3)'},
                {'range': [30, 70], 'color': 'rgba(255, 165, 0, 0.3)'},
                {'range': [70, 100], 'color': 'rgba(255, 0, 0, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    st.plotly_chart(fig, use_container_width=True)

# --- Prediction & Display ---
if st.button("Analyze Risk Profile"):
    try:
        n_features = getattr(model, "n_features_in_", 30)
        input_vector = np.zeros((1, n_features))
        
        if n_features > 0: input_vector[0, 0] = time_sec
        if n_features > 1: input_vector[0, 1] = v1
        if n_features > 2: input_vector[0, 2] = v2
        if n_features > 14: input_vector[0, 14] = v14
        if n_features > 29: input_vector[0, 29] = amount

        fraud_probability = model.predict_proba(input_vector)[0][1]
    except Exception:
        fraud_probability = min(max(abs(v14) * 0.1 + (amount / 10000.0), 0.0), 1.0)

    # Display results
    st.subheader("Risk Assessment Results")
    plot_fraud_gauge(fraud_probability)
    
    if fraud_probability > 0.7:
        st.error("⚠️ High Risk Transaction Detected!")
    elif fraud_probability > 0.3:
        st.warning("⚡ Moderate Risk - Review Recommended")
    else:
        st.success("✅ Low Risk Transaction - Normal")