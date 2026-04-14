import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

n_samples = 5000
n_anomalies = 150

base_date = datetime(2024, 1, 1)

normal_data = {
    'timestamp': [base_date + timedelta(minutes=i*5) for i in range(n_samples - n_anomalies)],
    'sensor_id': [f'S{random.randint(1, 20):03d}' for _ in range(n_samples - n_anomalies)],
    'temperature': np.random.normal(25, 3, n_samples - n_anomalies),
    'pressure': np.random.normal(101.3, 2, n_samples - n_anomalies),
    'humidity': np.random.normal(50, 10, n_samples - n_anomalies),
    'flow_rate': np.random.normal(100, 15, n_samples - n_anomalies),
    'vibration': np.random.normal(0.5, 0.1, n_samples - n_anomalies),
    'power_consumption': np.random.normal(500, 50, n_samples - n_anomalies),
    'status': ['normal'] * (n_samples - n_anomalies)
}

anomaly_timestamps = [base_date + timedelta(minutes=(n_samples - n_anomalies + i) * 5) 
                      for i in range(n_anomalies)]

anomaly_data = {
    'timestamp': anomaly_timestamps,
    'sensor_id': [f'S{random.randint(1, 20):03d}' for _ in range(n_anomalies)],
    'temperature': np.where(np.random.random(n_anomalies) > 0.5,
                            np.random.normal(40, 5, n_anomalies),
                            np.random.normal(10, 3, n_anomalies)),
    'pressure': np.where(np.random.random(n_anomalies) > 0.5,
                         np.random.normal(120, 5, n_anomalies),
                         np.random.normal(80, 3, n_anomalies)),
    'humidity': np.where(np.random.random(n_anomalies) > 0.5,
                         np.random.normal(90, 5, n_anomalies),
                         np.random.normal(10, 3, n_anomalies)),
    'flow_rate': np.where(np.random.random(n_anomalies) > 0.5,
                          np.random.normal(200, 20, n_anomalies),
                          np.random.normal(20, 5, n_anomalies)),
    'vibration': np.random.normal(2.0, 0.5, n_anomalies),
    'power_consumption': np.where(np.random.random(n_anomalies) > 0.5,
                                  np.random.normal(800, 50, n_anomalies),
                                  np.random.normal(200, 30, n_anomalies)),
    'status': ['anomaly'] * n_anomalies
}

df_normal = pd.DataFrame(normal_data)
df_anomaly = pd.DataFrame(anomaly_data)
df = pd.concat([df_normal, df_anomaly], ignore_index=True)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df['temperature'] = df['temperature'].clip(-10, 60)
df['pressure'] = df['pressure'].clip(50, 150)
df['humidity'] = df['humidity'].clip(0, 100)
df['flow_rate'] = df['flow_rate'].clip(0, 300)
df['vibration'] = df['vibration'].clip(0, 5)
df['power_consumption'] = df['power_consumption'].clip(0, 1000)

df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek

df.to_csv('anomaly_data.csv', index=False)
print(f"Generated {len(df)} sensor readings")
print(f"Normal samples: {len(df_normal)}, Anomaly samples: {len(df_anomaly)}")
print(f"Anomaly ratio: {len(df_anomaly)/len(df):.2%}")
print(df.head())
