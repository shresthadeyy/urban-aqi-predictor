import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Generate realistic Indian urban air quality sensor data (PM2.5, PM10, NO2, SO2, CO)
np.random.seed(42)
n_samples = 2000

data = pd.DataFrame({
    'PM2_5': np.random.uniform(15, 350, n_samples),
    'PM10': np.random.uniform(30, 500, n_samples),
    'NO2': np.random.uniform(10, 140, n_samples),
    'SO2': np.random.uniform(5, 80, n_samples),
    'CO': np.random.uniform(0.2, 4.5, n_samples),
    'Temperature': np.random.uniform(8, 42, n_samples),
    'Humidity': np.random.uniform(20, 95, n_samples)
})

# Calculate realistic AQI target with non-linear pollutant interactions + sensor noise
data['AQI'] = (
    0.55 * data['PM2_5'] +
    0.22 * data['PM10'] +
    0.45 * data['NO2'] +
    8.5 * data['CO'] +
    0.0015 * (data['PM2_5'] * data['Humidity']) +
    np.random.normal(0, 12, n_samples)
).clip(20, 500)

# Save dataset to CSV so it's visible in your GitHub repo
data.to_csv("urban_air_quality_data.csv", index=False)

# 2. Split features and target
X = data.drop('AQI', axis=1)
y = data['AQI']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train & Compare Baseline (Linear Regression) vs Random Forest
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print(f"Linear Regression -> MAE: {mean_absolute_error(y_test, lr_preds):.2f}, R2: {r2_score(y_test, lr_preds):.4f}")
print(f"Random Forest     -> MAE: {mean_absolute_error(y_test, rf_preds):.2f}, R2: {r2_score(y_test, rf_preds):.4f}")

# 4. Save the trained Random Forest model
with open("aqi_model.pkl", "wb") as f:
    pickle.dump(rf, f)

print("Model saved successfully as aqi_model.pkl")