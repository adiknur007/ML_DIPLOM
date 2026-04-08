import pickle
import numpy as np


with open('random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)


# [smart_1, smart_5, smart_187, smart_194, smart_197, smart_198, smart_199]
X = np.array([[86733981, 15, 0, 36, 4, 4, 0]])

prob = model.predict_proba(X)[0][1]
print(f"Істен шығу болжамы: {prob*100:.4f}%")