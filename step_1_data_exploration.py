import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# 1. Деректерді генерациялау
np.random.seed(42)
n_samples = 10000
start_date = datetime(2025, 10, 1)

models = ['WDC WD10EZEX', 'WDC WD20EZEX', 'Seagate ST8000DM004', 'Seagate ST4000DM004', 'HGST HUH728080ALE600']
capacities = [1e12, 2e12, 4e12, 8e12]

failure = np.random.binomial(1, 0.05, n_samples)

smart_194 = np.where(failure == 1, np.random.normal(52, 8, n_samples), np.random.normal(35, 5, n_samples))
smart_194 = np.clip(smart_194, 20, 70)

smart_5 = np.where(failure == 1, np.random.poisson(50, n_samples), np.random.poisson(2, n_samples))
smart_197 = np.where(failure == 1, np.random.poisson(10, n_samples), np.zeros(n_samples))
smart_198 = np.where(failure == 1, np.random.poisson(5, n_samples), np.zeros(n_samples))
smart_1 = np.where(failure == 1, np.random.exponential(300, n_samples), np.random.exponential(100, n_samples))

# 2. DataFrame құрастыру
df = pd.DataFrame({
    'date': [start_date + timedelta(days=i % 90) for i in range(n_samples)],
    'serial_number': [f'SN{i:08d}' for i in range(n_samples)],
    'model': np.random.choice(models, n_samples),
    'capacity_bytes': np.random.choice(capacities, n_samples),
    'failure': failure,
    'smart_1_raw': smart_1.astype(int),
    'smart_5_raw': smart_5.astype(int),
    'smart_7_raw': np.random.exponential(150, n_samples).astype(int),
    'smart_184_raw': np.random.poisson(1, n_samples).astype(int),
    'smart_187_raw': np.where(failure == 1, np.random.poisson(3, n_samples), np.random.poisson(0.1, n_samples)).astype(int),
    'smart_188_raw': np.random.poisson(1, n_samples).astype(int),
    'smart_193_raw': np.random.normal(50, 20, n_samples).astype(int),
    'smart_194_raw': smart_194.astype(int),
    'smart_197_raw': smart_197.astype(int),
    'smart_198_raw': smart_198.astype(int),
    'smart_199_raw': np.random.poisson(0.5, n_samples).astype(int),
    'smart_240_raw': np.random.normal(10000, 3000, n_samples).astype(int),
    'smart_241_raw': np.random.exponential(1e6, n_samples).astype(int),
    'smart_242_raw': np.random.exponential(2e6, n_samples).astype(int),
})

# 3. Сақтау және нәтиже
output_path = '2025-10-01.csv'
df.to_csv(output_path, index=False)

print(f"Dataset saved to: {output_path}")
print(f"Total samples: {len(df)}")
print(f"Failures: {df['failure'].sum()} ({(df['failure'].sum()/n_samples)*100:.1f}%)")