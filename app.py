# app.py

from flask import Flask, request, jsonify
from flask_cors import CORS
import mysql.connector
import pandas as pd
import joblib
import random

app = Flask(__name__)
CORS(app)

# ================== DATABASE CONNECTION ==================
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Ajay@1101",   # 🔴 change if needed
    database="climacare"
)

cursor = db.cursor(dictionary=True)

# ================== LOAD ML MODEL ==================
model = joblib.load("climacare_model.pkl")
le_location = joblib.load("location_encoder.pkl")
le_risk = joblib.load("risk_encoder.pkl")


# ================== REGISTER USER ==================
@app.route('/register', methods=['GET', 'POST'])
def register():
    try:
        data = request.get_json(force=True)

        query = """
        INSERT INTO users (login, name, dob, age, location, health)
        VALUES (%s, %s, %s, %s, %s, %s)
        """

        values = (
            data['login'],
            data['name'],
            data['dob'],
            data['age'],
            data['location'],
            data['health']
        )

        cursor.execute(query, values)
        db.commit()

        return jsonify({"message": "User stored successfully ✅"})

    except Exception as e:
        return jsonify({"error": str(e)})


# ================== GET LATEST USER ==================
@app.route('/get_user', methods=['GET'])
def get_user():
    try:
        cursor.execute("SELECT * FROM users ORDER BY id DESC LIMIT 1")
        user = cursor.fetchone()

        if user:
            return jsonify(user)
        else:
            return jsonify({"message": "No user found"})

    except Exception as e:
        return jsonify({"error": str(e)})


# ================== PREDICT RISK + SUGGESTIONS ==================
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    try:
        data = request.get_json(force=True)

        # Convert input to DataFrame
        # Create DataFrame only with required columns
        df_input = pd.DataFrame([{
            "temp": data["temp"],
            "humidity": data["humidity"],
            "pressure": data["pressure"],
            "wind_speed": data["wind_speed"],
            "visibility": data["visibility"],
            "age": data["age"],
            "location": data["location"]
        }])

        # Encode location
        df_input['location'] = le_location.transform(df_input['location'])

        # Predict risk
        pred = model.predict(df_input)
        risk = le_risk.inverse_transform(pred)[0]

        # Get user details
        age = data['age']
        health = data.get('health', 'normal')

        suggestions = []

        # ================= LOW =================
        if risk == "Low":
            suggestions.extend([
                "Safe climate conditions",
                "Maintain daily routine",
                "Drink enough water",
                "Light outdoor activities are safe",
                "No immediate health risks"
            ])

        # ================= MEDIUM =================
        elif risk == "Medium":
            suggestions.extend([
                "Avoid long exposure to sunlight",
                "Drink at least 2-3 liters of water",
                "Wear light and breathable clothes",
                "Take breaks during outdoor work"
            ])

            if age < 18:
                suggestions.append("Children should limit outdoor play time")

            if age > 50:
                suggestions.append("Elderly should take frequent rest")

            if health != "normal":
                suggestions.append("Monitor your health regularly")

        # ================= HIGH =================
        elif risk == "High":
            suggestions.extend([
                "Avoid outdoor activities as much as possible",
                "Stay hydrated with ORS or electrolyte drinks",
                "Use sunscreen and protective clothing",
                "Stay in cool or shaded places",
                "Avoid heavy physical work"
            ])

            if age > 50:
                suggestions.append("High risk for elderly – stay indoors")

            if health != "normal":
                suggestions.append("Consult a doctor if discomfort occurs")

            if data['visibility'] < 3000:
                suggestions.append("Wear a mask due to poor air quality")

        # ================= CRITICAL =================
        else:
            suggestions.extend([
                "Stay indoors at all times",
                "Avoid any physical exertion",
                "Use air purifier if available",
                "Drink electrolyte fluids regularly",
                "Keep emergency contacts ready"
            ])

            if age > 50:
                suggestions.append("Elderly must strictly avoid outdoor exposure")

            if health != "normal":
                suggestions.append("Immediate medical attention recommended")

            if data['visibility'] < 1500:
                suggestions.append("Severe pollution – use N95 mask")

        return jsonify({
            "risk_level": risk,
            "suggestion": random.choice(suggestions) if suggestions else "Stay safe"
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# ================== RUN APP ==================
if __name__ == '__main__':
    app.run(debug=True)