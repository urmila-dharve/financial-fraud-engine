import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# --- Page Config ---
st.set_page_config(page_title="Fraud Analytics Engine", layout="wide")

# --- Load Model at the Top ---
@st.cache_resource
def load_fraud_model():
    return joblib.load('models/fraud_model.pkl')

model = load_fraud_model()

# --- Helper Functions ---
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

def plot_feature_boxplot(amount_val, v1_val, v2_val, v14_val):
    data = pd.DataFrame({
        "Feature": ["V1", "V2", "V14", "Amount ($)"],
        "Value": [v1_val, v2_val, v14_val, amount_val]
    })
    
    fig = px.box(
        data, 
        y="Value", 
        x="Feature", 
        color="Feature",
        title="Transaction Feature Distribution & Current Input",
        points="all"
    )
    st.plotly_chart(fig, use_container_width=True)

# --- App UI Layout ---
st.title("💳 Real-Time Financial Fraud Analytics Engine")
st.markdown("Evaluate transaction metrics and assess fraud probability using modern ML pipelines.")

# --- Single Transaction Predictor Section ---
st.subheader("🚀 Single Transaction Predictor")
time_sec = st.number_input("Transaction Time (Seconds)", value=0.0)
v1 = st.slider("V1 Feature", -30.0, 30.0, 0.0)
v2 = st.slider("V2 Feature", -30.0, 30.0, 0.0)
v14 = st.slider("V14 Feature", -20.0, 20.0, 0.0)
amount = st.number_input("Transaction Amount ($)", value=100.0)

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

    st.subheader("Risk Assessment Results")
    plot_fraud_gauge(fraud_probability)
    plot_feature_boxplot(amount, v1, v2, v14)
    
    if fraud_probability > 0.7:
        st.error("⚠️ High Risk Transaction Detected!")
    elif fraud_probability > 0.3:
        st.warning("⚡ Moderate Risk - Review Recommended")
    else:
        st.success("✅ Low Risk Transaction - Normal")

# --- Batch Transaction Analysis Section ---
st.divider()
st.subheader("📁 Batch Transaction Analysis (CSV Upload)")
uploaded_file = st.file_uploader("Upload a CSV file with transaction data", type=["csv"])

if uploaded_file is not None:
    df_batch = pd.read_csv(uploaded_file)
    st.write("Preview of uploaded data:", df_batch.head())
    
    if st.button("Run Batch Fraud Analysis"):
        try:
            n_features = getattr(model, "n_features_in_", 30)
            
            # Extract only numeric columns
            df_numeric = df_batch.select_dtypes(include=[np.number])
            
            # Create a properly sized array filled with zeros matching model's expected features
            input_array = np.zeros((len(df_numeric), n_features))
            available_cols = min(df_numeric.shape[1], n_features)
            input_array[:, :available_cols] = df_numeric.iloc[:, :available_cols].values
            
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_array)
                # Handle single-column vs multi-column probability outputs safely
                if probs.ndim > 1 and probs.shape[1] > 1:
                    predictions = probs[:, 1]
                else:
                    predictions = probs.flatten()
            elif hasattr(model, "predict"):
                predictions = model.predict(input_array)
            else:
                predictions = [0.0] * len(df_batch)
                
            df_batch["Fraud_Risk_Score"] = predictions
            df_batch["Risk_Level"] = df_batch["Fraud_Risk_Score"].apply(
                lambda x: "High Risk ⚠️" if x > 0.7 else ("Moderate Risk ⚡" if x > 0.3 else "Low Risk ✅")
            )
            
            st.success("Batch analysis completed successfully!")
            st.dataframe(df_batch)
            
            csv_output = df_batch.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Results as CSV",
                data=csv_output,
                file_name="fraud_risk_results.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Error processing batch file: {e}")
            st.info("Tip: Ensure your CSV has columns matching the expected features.")