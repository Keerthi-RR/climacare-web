import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import pickle

# Generate dataset (replace later with Kaggle)
data = []

for i in range(1500):
    age = np.random.randint(18, 70)
    temp = np.random.randint(20, 45)
    humidity = np.random.randint(30, 90)
    aqi = np.random.randint(50, 300)
    activity = np.random.randint(0, 3)
    sensitivity = np.random.randint(1, 4)

    # RULE BASED LABEL
    if aqi > 200 or temp > 38 or sensitivity == 3:
        risk = 2  # High
    elif aqi > 120 or temp > 32:
        risk = 1  # Medium
    else:
        risk = 0  # Low

    data.append([age, temp, humidity, aqi, activity, sensitivity, risk])

df = pd.DataFrame(data, columns=[
    "age","temp","humidity","aqi","activity","sensitivity","risk"
])

X = df.drop("risk", axis=1)
y = df["risk"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy * 100)

# Save model
pickle.dump(model, open("model.pkl", "wb"))