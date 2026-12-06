import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import shap
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def train_and_score(input_path='data/risk_scored.csv', output_path='data/final_scored.csv'):
    print("Loading risk-scored data...")
    df = pd.read_csv(input_path)

    # Define the features for the ML model
    # We use the degrees (connections) and the value of the car
    features = ['phone_degree', 'address_degree', 'id_degree', 'vehicle_value']
    
    # Fill any missing values with 0 just in case
    X = df[features].fillna(0)

    print("Training Isolation Forest model...")
    # Contamination = 0.05 means we expect about 5% of the data to be anomalies
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X)

    # Get anomaly scores (-1 means anomaly, 1 means normal)
    # decision_function returns the raw score; lower = more anomalous
    df['ml_anomaly_score'] = model.decision_function(X)
    df['ml_is_anomaly'] = model.predict(X)

    print("Calculating SHAP explanations...")
    # We use SHAP to explain the model's decisions
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Add SHAP values to the dataframe for the dashboard later
    # SHAP values tell us how much each feature contributed to the anomaly score
    for i, feature in enumerate(features):
        df[f'shap_{feature}'] = shap_values[:, i]

    # Save the final data
    df.to_csv(output_path, index=False)
    
    print(f"\nMachine Learning scoring complete! Saved to {output_path}")
    
    # Let's look at the top 5 most anomalous entities according to the ML model
    print("\n--- TOP 5 ML-DETECTED ANOMALIES ---")
    
    # Sort by ml_anomaly_score (lowest/most negative is most anomalous)
    top_ml = df.sort_values(by='ml_anomaly_score', ascending=True).head(5)
    print(top_ml[['trn_id', 'vehicle_value', 'phone_degree', 'ml_anomaly_score', 'ml_is_anomaly']].to_string(index=False))

if __name__ == "__main__":
    train_and_score()