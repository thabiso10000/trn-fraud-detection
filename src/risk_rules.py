import pandas as pd

def apply_risk_rules(input_path='data/graph_features.csv', output_path='data/risk_scored.csv'):
    print("Loading graph features...")
    df = pd.read_csv(input_path)

    print("Applying AML (Anti-Money Laundering) Rules...")
    
    # We will create a base score of 0
    df['rule_score'] = 0
    df['flags'] = "" # To store the reasons why an entity was flagged

    # Rule 1: Deceased Identity (Ghost Owner)
    # The SIU found that people who are dead are somehow buying cars.
    mask_deceased = df['id_status'] == 'deceased'
    df.loc[mask_deceased, 'rule_score'] += 50
    df.loc[mask_deceased, 'flags'] += "Deceased ID | "

    # Rule 2: High Phone Reuse
    # If a single phone number is linked to more than 5 different IDs, it's a mule network.
    mask_phone = df['phone_degree'] > 5
    df.loc[mask_phone, 'rule_score'] += 30
    df.loc[mask_phone, 'flags'] += "Shared Phone Network | "

    # Rule 3: High-Value Vehicle without scrutiny
    # Luxury cars over R3 million.
    mask_luxury = df['vehicle_value'] >= 3000000
    df.loc[mask_luxury, 'rule_score'] += 20
    df.loc[mask_luxury, 'flags'] += "High-Value Asset | "

    # Rule 4: Address Clustering
    # Too many people registered at the exact same address.
    mask_address = df['address_degree'] > 5
    df.loc[mask_address, 'rule_score'] += 15
    df.loc[mask_address, 'flags'] += "Shared Address | "

    # Clean up the flags string (remove trailing pipe)
    df['flags'] = df['flags'].str.rstrip(' | ')

    # Sort by highest risk score
    df = df.sort_values(by='rule_score', ascending=False)

    # Save the results
    df.to_csv(output_path, index=False)
    
    print(f"Risk rules applied and saved to {output_path}")
    print("\n--- TOP 5 HIGHEST RISK ENTITIES ---")
    
    # Show top 5 riskiest entities
    top_5 = df.head(5)[['trn_id', 'vehicle_value', 'rule_score', 'flags']]
    print(top_5.to_string(index=False))

if __name__ == "__main__":
    apply_risk_rules()