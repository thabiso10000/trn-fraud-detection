import pandas as pd
import networkx as nx

def compute_graph_features(input_path='data/synthetic_trn.csv', output_path='data/graph_features.csv'):
    print("Loading data...")
    df = pd.read_csv(input_path)

    # We will build a graph where nodes are IDs, Phones, and Addresses.
    # If an ID is linked to a Phone, we draw an edge between them.
    G = nx.Graph()

    print("Building network graph...")
    for index, row in df.iterrows():
        id_node = f"ID_{row['id_number']}"
        phone_node = f"PHONE_{row['phone']}"
        address_node = f"ADDR_{row['address']}"

        # Link ID to Phone
        G.add_edge(id_node, phone_node)
        
        # Link ID to Address
        G.add_edge(id_node, address_node)

    # Now we calculate the "Degree" (number of connections) for each node.
    # A normal ID will have 1 phone and 1 address (Degree = 2). 
    # A fraudster's phone might be linked to 30 different IDs (Degree = 30).
    print("Calculating network features...")
    degree_dict = dict(G.degree())

    # We only want to extract features for the ID numbers
    features_list = []
    
    for index, row in df.iterrows():
        id_node = f"ID_{row['id_number']}"
        phone_node = f"PHONE_{row['phone']}"
        address_node = f"ADDR_{row['address']}"

        features_list.append({
            'trn_id': row['trn_id'],
            'id_number': row['id_number'],
            'id_degree': degree_dict.get(id_node, 0),
            'phone_degree': degree_dict.get(phone_node, 0),
            'address_degree': degree_dict.get(address_node, 0),
            'vehicle_value': row['vehicle_value'],
            'id_status': row['id_status']
        })

    # Convert to a dataframe and save
    features_df = pd.DataFrame(features_list)
    features_df.to_csv(output_path, index=False)
    
    print(f"Graph features saved to {output_path}")
    print("\nSample of suspicious entities (Phone reused > 5 times):")
    print(features_df[features_df['phone_degree'] > 5].head())

if __name__ == "__main__":
    compute_graph_features()