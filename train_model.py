# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_excel("ClimaCare_dataset_1000.xlsx")

# Encode categorical columns
le_location = LabelEncoder()
df['location'] = le_location.fit_transform(df['location'])

le_risk = LabelEncoder()
df['risk_level'] = le_risk.fit_transform(df['risk_level'])

# Features & Target
X = df[['temp', 'humidity', 'pressure', 'wind_speed', 'visibility', 'age', 'location']]
y = df['risk_level']

# Train-Test Split (75% train, 25% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Model
model = DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model and encoders
joblib.dump(model, "climacare_model.pkl")
joblib.dump(le_location, "location_encoder.pkl")
joblib.dump(le_risk, "risk_encoder.pkl")

print("Model saved successfully!")