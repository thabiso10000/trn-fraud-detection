import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import shap
import numpy as np

# Set page config
st.set_page_config(page_title="TRN Fraud Detection", layout="wide")

st.title("🚘 SIU TRN Fraud Detection Prototype")
st.markdown("""
This dashboard simulates an Anti-Money Laundering (AML) system inspired by the South African SIU investigation into unverifiable luxury vehicles.
*Search for a TRN ID below to view its risk profile, network connections, and Machine Learning explanations.*
""")

# Load the final scored data
@st.cache_data
def load_data():
    return pd.read_csv('data/final_scored.csv')

try:
    df = load_data()
except FileNotFoundError:
    st.error("Data not found. Please run the data generation and scoring scripts first.")
    st.stop()

# Sidebar for search
st.sidebar.header("Search Entity")
search_trn = st.sidebar.selectbox("Select a TRN ID:", df['trn_id'].head(50).tolist() + df[df['ml_is_anomaly'] == -1]['trn_id'].head(10).tolist())

# Filter data for the selected entity
entity_data = df[df['trn_id'] == search_trn].iloc[0]

# Layout: Two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Entity Profile")
    st.write(f"**TRN ID:** {entity_data['trn_id']}")
    st.write(f"**ID Status:** {entity_data['id_status'].upper()}")
    st.write(f"**Vehicle Value:** R {entity_data['vehicle_value']:,.2f}")
    
    # Risk Score Display
    if entity_data['ml_is_anomaly'] == -1:
        st.error("🚨 **HIGH RISK: Flagged by ML Model**")
    else:
        st.success("✅ **LOW RISK: Normal Pattern**")
        
    st.write(f"**Rule Score:** {entity_data['rule_score']} / 100")
    st.write(f"**Flags:** {entity_data['flags'] if pd.notna(entity_data['flags']) else 'None'}")
    
    st.subheader("Network Features")
    st.write(f"Phone Reuse (Degree): {entity_data['phone_degree']}")
    st.write(f"Address Reuse (Degree): {entity_data['address_degree']}")

with col2:
    st.subheader("Why was this flagged? (SHAP Explanation)")
    st.markdown("This chart shows how much each feature contributed to the ML model's decision. Positive values push the entity towards being an anomaly.")
    
    # Extract SHAP values for this specific entity
    features = ['phone_degree', 'address_degree', 'id_degree', 'vehicle_value']
    shap_values = [entity_data[f'shap_{f}'] for f in features]
    
    # Create a dataframe for plotting
    shap_df = pd.DataFrame({
        'Feature': features,
        'SHAP Value': shap_values
    }).sort_values(by='SHAP Value', key=abs, ascending=True)
    
    # Plot using matplotlib for clean streamlit integration
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['red' if val > 0 else 'blue' for val in shap_df['SHAP Value']]
    ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
    ax.set_xlabel("Impact on Anomaly Score")
    ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    st.pyplot(fig)

st.markdown("---")
st.markdown("**Project by [Your Name]** | Data sourced synthetically based on SIU public findings.")