# Experiment 8: Linear Regression on Weather History Dataset
# Train LinearRegression, evaluate metrics (MAE, MSE, RMSE, R2),
# and plot actual vs. predicted values and residual distribution.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# Load dataset and inspect structure
data = pd.read_csv("weatherHistory.csv")
print(data.head())
print(data.info())
print(data.describe())
# Drop missing rows and define features (X) and target (y)
data = data.dropna()
feature_cols = [
    "Humidity",
    "Wind Speed (km/h)",
    "Visibility (km)",
    "Pressure (millibars)"
]
X = data[feature_cols]
y = data["Temperature (C)"]
# Split into training (75%) and testing (25%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
# Train Linear Regression model and generate predictions
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
# Compute evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print("Mean Absolute Error:", round(mae, 4))
print("Mean Squared Error:", round(mse, 4))
print("Root Mean Squared Error:", round(rmse, 4))
print("R² Score:", round(r2, 4))
coefficients = pd.DataFrame(model.coef_, index=X.columns, columns=["Coefficient"])
print(coefficients)

