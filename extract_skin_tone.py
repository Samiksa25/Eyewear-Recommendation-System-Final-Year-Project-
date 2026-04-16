import joblib
import numpy as np

model = joblib.load("face_shape_model.pkl")
scaler = joblib.load("scaler.pkl")

# Example dummy features (replace with a known training example)
features = np.array([[1.0, 0.8, 0.9, 1.2]])
scaled = scaler.transform(features)
pred = model.predict(scaled)

print("Prediction:", pred)
