import joblib
import numpy as np

# Load model
model = joblib.load("eduaccess_model.pkl")

# Example student input (CHANGE VALUES)
input_data = np.array([[ 
    18,1,0,1,2,
    85,60,58,62,55,75,
    0,2,4,
    60,2,1,1,
    1,3,2,4,
    1,1,1,
    4,2,2,
    25,63,2,4
]])

# Predict
prediction = model.predict(input_data)

# Output
if prediction[0] == 0:
    print("No Learning Gap ✅")
elif prediction[0] == 1:
    print("Moderate Learning Gap ⚠️")
else:
    print("Severe Learning Gap 🚨")