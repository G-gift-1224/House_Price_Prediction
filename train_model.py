# ===============================
# Housing Price Prediction Model
# ===============================

import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

import pickle

# -------------------------------
# 1 Load Data
# -------------------------------

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print("Train shape:", train.shape)

# -------------------------------
# 2 Data Cleaning
# -------------------------------

# Remove ID column
train.drop("Id", axis=1, inplace=True)

# Handle Missing Values
train = train.fillna(train.median(numeric_only=True))

# For categorical values
train = train.fillna("None")

# -------------------------------
# 3 Convert Categorical Data
# -------------------------------

train = pd.get_dummies(train)

# Align test dataset
test = pd.get_dummies(test)

train, test = train.align(test, join="left", axis=1, fill_value=0)

# -------------------------------
# 4 Define Features
# -------------------------------

features = [
"OverallQual",
"GrLivArea",
"GarageCars",
"TotalBsmtSF",
"YearBuilt"
]

X = train[features]
y = train["SalePrice"]

# -------------------------------
# 5 Train Test Split
# -------------------------------

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 6 Feature Scaling
# -------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# -------------------------------
# 7 Train Multiple Models
# -------------------------------

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=10),
    "Lasso": Lasso(alpha=0.001),
    "DecisionTree": DecisionTreeRegressor(),
    "RandomForest": RandomForestRegressor(n_estimators=200)
}

results = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    preds = model.predict(X_val)

    mse = mean_squared_error(y_val, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_val, preds)

    results[name] = [mse, rmse, r2]

    print("\nModel:", name)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2:", r2)

# -------------------------------
# 8 Select Best Model
# -------------------------------

best_model = RandomForestRegressor(n_estimators=200)
best_model.fit(X_train, y_train)

# -------------------------------
# 9 Save Model
# -------------------------------

pickle.dump(best_model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model Saved Successfully!")

importances = best_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
})

feature_importance = feature_importance.sort_values(
    by="Importance", ascending=False
)

print(feature_importance.head(10))

# Plot
plt.figure(figsize=(10,6))
sns.barplot(x="Importance", y="Feature",
            data=feature_importance.head(10))
plt.title("Top 10 Important Features")
plt.show()