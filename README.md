# 🚘 TRN Fraud Detection Prototype (SIU Inspired)

## 📌 Project Overview
This project is an end-to-end Anti-Money Laundering (AML) and fraud detection prototype inspired by the recent Special Investigating Unit (SIU) investigation in South Africa. The SIU discovered over 100 luxury vehicles (Bentleys, Ferraris, etc.) registered to unverifiable identities, deceased individuals, and shared phone numbers.

Because real NaTIS and Home Affairs data is highly restricted, this project uses **synthetically generated data** to simulate these exact fraud patterns and builds a pipeline to detect them.

![Dashboard Screenshot](dashboard_screenshot.png)

## 🛠️ Tech Stack
- **Data Generation:** Python, Faker (simulating deceased IDs, mule networks, and luxury vehicles)
- **Network Analysis:** NetworkX (mapping relationships between IDs, Phones, and Addresses)
- **Rule Engine:** Pandas (hardcoded AML compliance rules)
- **Machine Learning:** Scikit-Learn (Isolation Forest for unsupervised anomaly detection)
- **Explainable AI:** SHAP (explaining *why* the ML model flagged an entity)
- **Dashboard:** Streamlit & Matplotlib

## 🚀 How to Run This Project Locally

**1. Clone the repository and navigate to the folder:**
```bash
git clone https://github.com/thabiso10000/trn-fraud-detection.git
cd trn-fraud-detection
