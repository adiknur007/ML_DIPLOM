import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight

# 1. Деректерді жүктеу
df = pd.read_csv('2025-10-01.csv')

# 2. Белгілерді таңдау (Feature Selection)
SELECTED_FEATURES = [
    'smart_1_raw',
    'smart_5_raw',
    'smart_187_raw',
    'smart_194_raw',
    'smart_197_raw',
    'smart_198_raw',
    'smart_199_raw'
]

X = df[SELECTED_FEATURES].copy()
y = df['failure'].copy()

# 3. Деректерді Train/Test жиынтығына бөлу (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Кластар дисбалансына салмақ есептеу
class_weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y),
    y=y
)

# 5. Нормализация (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Нәтижелерді файлдарға сақтау
path = '/home/elmadmin/my_ml_project/'
np.save(path + 'X_train.npy', X_train.values)
np.save(path + 'X_test.npy', X_test.values)
np.save(path + 'X_train_scaled.npy', X_train_scaled)
np.save(path + 'X_test_scaled.npy', X_test_scaled)
np.save(path + 'y_train.npy', y_train.values)
np.save(path + 'y_test.npy', y_test.values)

with open(path + 'feature_names.pkl', 'wb') as f:
    pickle.dump(SELECTED_FEATURES, f)
with open(path + 'scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Статистиканы шығару
print(f"Data prepared successfully")
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
print(f"Features used: {len(SELECTED_FEATURES)}")
print(f"Class weights: 0 -> {class_weights[0]:.2f}, 1 -> {class_weights[1]:.2f}")