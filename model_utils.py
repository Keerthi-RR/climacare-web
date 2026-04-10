# model_utils.py

import pandas as pd
import joblib

# Load saved model
model = joblib.load("climacare_model.pkl")
le_location = joblib.load("location_encoder.pkl")
le_risk = joblib.load("risk_encoder.pkl")


def predict_risk(data):
    df_input = pd.DataFrame([data])

    df_input['location'] = le_location.transform(df_input['location'])

    pred = model.predict(df_input)
    risk = le_risk.inverse_transform(pred)

    return risk[0]


def get_suggestions(risk, age, location):

    if risk == "Low":
        return "Safe condition. Maintain normal activities."

    elif risk == "Medium":
        if age < 18:
            return "Avoid playing in sun for long time."
        elif age < 50:
            return "Stay hydrated and avoid heat exposure."
        else:
            return "Take rest and avoid outdoor activity."

    elif risk == "High":
        if location == "Mumbai":
            return "High pollution + heat. Wear mask and drink water."
        return "Avoid outdoor work. Drink ORS."

    elif risk == "Critical":
        return "Stay indoors. Use protection. Seek medical help if needed."