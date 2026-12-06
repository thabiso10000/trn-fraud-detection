import pandas as pd
import random
from faker import Faker

# Changed to default locale to avoid the en_ZA error
fake = Faker() 
random.seed(42)

# Helper functions for fake SA formats
def fake_sa_id():
    return f"{random.randint(700000, 999999)}{random.randint(1000, 9999)}{random.randint(10, 99)}"

def fake_sa_phone():
    return f"+27 8{random.randint(1, 4)} {random.randint(100, 999)} {random.randint(1000, 9999)}"

def generate_data(num_records=5000):
    data = []
    
    # 1. Generate Normal Records
    for i in range(num_records):
        data.append({
            'trn_id': f"TRN{100000+i}",
            'id_number': fake_sa_id(), 
            'phone': fake_sa_phone(),
            'address': fake.address().replace('\n', ', '),
            'vehicle_model': random.choice(['Toyota', 'VW', 'Ford', 'Hyundai', 'Kia']),
            'vehicle_value': random.randint(100000, 500000),
            'registration_date': fake.date_between(start_date='-2y', end_date='today'),
            'id_status': 'alive',
            'dob': fake.date_of_birth(minimum_age=18, maximum_age=80),
            'passport_number': fake.bothify(text='??######')
        })

    # 2. Inject Anomaly A: Deceased Identities (Ghost Owners)
    for i in range(50):
        data.append({
            'trn_id': f"TRN{900000+i}",
            'id_number': fake_sa_id(),
            'phone': fake_sa_phone(),
            'address': fake.address().replace('\n', ', '),
            'vehicle_model': random.choice(['Bentley', 'Ferrari', 'Lamborghini', 'McLaren']),
            'vehicle_value': random.randint(4000000, 9000000),
            'registration_date': fake.date_between(start_date='-1y', end_date='today'),
            'id_status': 'deceased', # The anomaly
            'dob': fake.date_of_birth(minimum_age=18, maximum_age=90),
            'passport_number': fake.bothify(text='??######')
        })

    # 3. Inject Anomaly B: Phone Number Reuse (Mule networks)
    ghost_phone = "+27 82 555 0000"
    for i in range(30):
        data.append({
            'trn_id': f"TRN{950000+i}",
            'id_number': fake_sa_id(),
            'phone': ghost_phone, # Same phone used 30 times
            'address': fake.address().replace('\n', ', '),
            'vehicle_model': random.choice(['Maserati', 'Aston Martin', 'Bentley']),
            'vehicle_value': random.randint(3000000, 6000000),
            'registration_date': fake.date_between(start_date='-1y', end_date='today'),
            'id_status': 'alive',
            'dob': fake.date_of_birth(minimum_age=18, maximum_age=80),
            'passport_number': fake.bothify(text='??######')
        })

    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Save to the data folder
    df.to_csv('data/synthetic_trn.csv', index=False)
    print(f"Successfully generated {len(df)} records and saved to data/synthetic_trn.csv")

if __name__ == "__main__":
    generate_data()