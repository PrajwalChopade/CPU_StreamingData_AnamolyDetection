import json
import joblib
import numpy as np

model = joblib.load("anomaly_model.pkl")

def run(raw_data):
    data = json.loads(raw_data)

    cpu = np.array(data["cpu"]).reshape(-1, 1)

    prediction = model.predict(cpu)

    return {
        "prediction": prediction.tolist()
    }