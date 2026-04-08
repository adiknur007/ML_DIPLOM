import numpy as np
import pandas as pd
import pickle

# 1. Модельді және баптауларды жүктеу
path = '/home/elmadmin/Desktop/diplom/'
with open(path + 'random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open(path + 'feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)


# 2. Болжам жасау функциясы
def get_disk_alert(smart_metrics_dict):
    # Деректерді модельге қажетті ретпен дайындау
    X = np.array([[smart_metrics_dict[f] for f in feature_names]])

    # Ықтималдықты есептеу
    probability = model.predict_proba(X)[0][1]

    # Деңгейлерді анықтау
    if probability < 0.3:
        alert_level = 'GREEN'
        action = 'Monitor normally'
    elif probability < 0.7:
        alert_level = 'YELLOW'
        action = 'Prepare replacement'
    else:
        alert_level = 'RED'
        action = 'Replace immediately'

    return alert_level, probability, action


# 3. Жаңа деректер жиынтығымен (CSV) жұмыс істеу
def process_new_dataset(file_path):
    df = pd.read_csv(file_path)

    # Тек қажетті бағандарды алу
    X = df[feature_names].values

    # Болжамдарды қосу
    df['failure_probability'] = model.predict_proba(X)[:, 1]

    # Алерт деңгейлерін тағайындау
    def classify(prob):
        if prob < 0.3:
            return 'GREEN'
        elif prob < 0.7:
            return 'YELLOW'
        else:
            return 'RED'

    df['alert_level'] = df['failure_probability'].apply(classify)
    return df


# Қолдану мысалы (Жеке диск үшін)
test_metrics = {
    'smart_1_raw': 450,
    'smart_5_raw': 25,
    'smart_187_raw': 5,
    'smart_194_raw': 55,
    'smart_197_raw': 5,
    'smart_198_raw': 3,
    'smart_199_raw': 4
}

level, prob, act = get_disk_alert(test_metrics)
print(f"Alert: {level} | Probability: {prob:.2f} | Action: {act}")

# Қолдану мысалы (CSV файл үшін)
# results = process_new_dataset('data_Q4_2025.csv')
# results.to_csv('predictions_results.csv', index=False)