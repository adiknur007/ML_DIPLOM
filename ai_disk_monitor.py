import subprocess
import re
import pickle
import numpy as np
import sys

# Баптаулар
MODEL_PATH = 'random_forest_model.pkl'
DISK_PATH = '/dev/sda'  # Тексерілетін диск жолы


def get_smart_raw_data(disk):
    """smartctl бағдарламасын іске қосады және RAW мәндерін талдайды"""
    try:
        output = subprocess.check_output(['sudo', 'smartctl', '-A', disk], encoding='utf-8')
    except subprocess.CalledProcessError as e:
        print(f"Дискіге хабарласу кезінде қате шықты: {e}")
        return None

    # Қажетті ID тізімі
    target_ids = ['1', '5', '187', '194', '197', '198', '199']
    results = {}

    for line in output.splitlines():
        parts = line.split()
        # Жолдың ID-ден басталуын және бағандар санының жеткіліктілігін тексеру
        if len(parts) > 9 and parts[0] in target_ids:
            try:
                # RAW_VALUE мәні 10-шы бағанда орналасқан (индекс 9)
                raw_val = parts[9]
                # Артық таңбаларды алып тастау
                raw_val_clean = re.sub(r'[^0-9]', '', raw_val)
                results[parts[0]] = int(raw_val)
            except (ValueError, IndexError):
                continue

    # Модель үшін деректерді дұрыс ретпен жинақтау
    ordered_values = [
        results.get('1', 0),
        results.get('5', 0),
        results.get('187', 0),
        results.get('194', 0),
        results.get('197', 0),
        results.get('198', 0),
        results.get('199', 0)
    ]
    return ordered_values


def main():
    # 1. Модельді жүктеу
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print(f"Модель файлы {MODEL_PATH} табылмады!")
        return

    # 2. Дискіден деректер алу
    print(f"Деректер оқылуда: {DISK_PATH}...")
    raw_features = get_smart_raw_data(DISK_PATH)

    if not raw_features:
        print("SMART деректерін алу мүмкін болмады.")
        return

    # 3. Болжам жасау
    X = np.array([raw_features])
    probability = model.predict_proba(X)[0][1]

    # 4. Нәтижені шығару
    if probability > 0.7:
        alert = 'RED (Критикалық)'
    elif probability > 0.3:
        alert = 'YELLOW (Назар аударыңыз)'
    else:
        alert = 'GREEN (Қалыпты)'

    print("\n" + "=" * 40)
    print(f"ЖИ ТАЛДАУ НӘТИЖЕСІ:")
    print(f"Мәртебе: {alert}")
    print(f"Істен шығу ықтималдығы: {probability * 100:.4f}%")
    print("=" * 40)

    if probability > 0.3:
        print("Деректердің резервтік көшірмесін тексеру ұсынылады!")


if __name__ == "__main__":
    main()