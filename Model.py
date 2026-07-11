"""
project.py - Model training and evaluation for House Price Prediction
Group 16 | AI130 | Spring 2026
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
import matplotlib.pyplot as plt
import pickle

try:
    df = pd.read_csv("AmesHousing.csv")
except FileNotFoundError:
    print("Error: AmesHousing.csv not found!")

# Select required columns
df = df[["Gr Liv Area", "Overall Qual", "Garage Cars",
         "Total Bsmt SF", "Year Built", "Full Bath", "SalePrice"]]

# Handle missing values
df = df.fillna(df.median(numeric_only=True))
df = df.dropna(subset=["SalePrice"])

print(df)

X = df[["Gr Liv Area", "Overall Qual", "Garage Cars",
        "Total Bsmt SF", "Year Built", "Full Bath"]]

y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

model = LinearRegression()   
model.fit(X_train_scaled, y_train)

model_prediction = model.predict(X_test_scaled)

mae  = mean_absolute_error(y_test, model_prediction)
rmse = root_mean_squared_error(y_test, model_prediction)
r2   = r2_score(y_test, model_prediction)


plt.scatter(y_test, model_prediction, color='royalblue', alpha=0.5, s=30, label='Predicted')


max_val = max(max(y_test), max(model_prediction))
min_val = min(min(y_test), min(model_prediction))

plt.plot([min_val, max_val], [min_val, max_val], color='darkorange', linestyle='--', linewidth=2, label='Perfect Prediction')


plt.grid(True, linestyle=':', alpha=0.6)

plt.legend(loc='upper left')

plt.show()

print("Model Evaluation Report")
print("=" * 40)
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Root Mean Squared Error: {rmse:.2f}")
print(f"R2 : {r2:.2f}")
print("=" * 40)

try:
    pickle.dump(model, open("HousePredictModel.pkl", "wb"))
    print("Model saved successfully!")
except Exception as e:
    print(f"Error saving model: {e}")