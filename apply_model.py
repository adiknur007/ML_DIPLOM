import pickle
import numpy as np

# модель
with open('random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Әр түрлі сценарий
test_cases = {
    ' Сау диск': [50, 0, 0, 35, 0, 0, 0],
    ' Ескерту': [150, 10, 1, 45, 2, 0, 1],
    ' Нашар': [400, 35, 5, 58, 8, 3, 2],
}

features_names = ['smart_1_raw', 'smart_5_raw', 'smart_187_raw',
                  'smart_194_raw', 'smart_197_raw', 'smart_198_raw',
                  'smart_199_raw']

print("=" * 60)
print("Тест")
print("=" * 60)

for name, values in test_cases.items():
    X = np.array([values])
    prob = model.predict_proba(X)[0][1]
    alert = 'RED' if prob > 0.7 else 'YELLOW' if prob > 0.3 else 'GREEN'

    print(f"\n{name}")
    for feature, value in zip(features_names, values):
        print(f"  {feature:20} = {value}")
    print(f"  → Істен шығу: {prob * 100:.1f}% [{alert}]")

print("\n" + "=" * 60)