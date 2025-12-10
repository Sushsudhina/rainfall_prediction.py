# Rainfall Prediction using Linear Regression
# Simple ML project for beginners

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

data = {
    "temperature": [28, 30, 32, 35, 33, 31, 29],
    "humidity":    [80, 82, 85, 88, 86, 83, 81],
    "rainfall":    [120, 130, 150, 180, 160, 140, 135]
}

df = pd.DataFrame(data)

X = df[["temperature", "humidity"]]
y = df["rainfall"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mse = mean_squared_error(y_test, predictions)

print("Mean Squared Error:", mse)
print("Predicted Rainfall:", predictions)
