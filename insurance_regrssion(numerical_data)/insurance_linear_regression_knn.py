# Part A (1/2): Insurance Cost Regression: EDA, Preprocessing, Linear Regression and KNN

# 1. Install and import

# Requirements: pip install kagglehub numpy pandas matplotlib seaborn scikit-learn joblib

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load the data

import kagglehub

path = kagglehub.dataset_download("mirichoi0218/insurance")
df = pd.read_csv(os.path.join(path, "insurance.csv"))

print(df.shape)
print(df.head())

# 3. Exploratory data analysis

df.info()
print(df.isna().sum())
print("Duplicated rows:", df.duplicated().sum())

print(df.describe())

df[["age", "bmi", "children", "charges"]].hist(bins=30, figsize=(10, 6))
plt.show()

sns.boxplot(data=df, x="smoker", y="charges")
plt.show()

sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker")
plt.show()

df_corr = df.copy()
df_corr["sex"] = (df_corr["sex"] == "male").astype(int)
df_corr["smoker"] = (df_corr["smoker"] == "yes").astype(int)

plt.figure(figsize=(6, 5))
sns.heatmap(df_corr.drop(columns="region").corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.show()

# 4. Preprocessing

df = df.drop_duplicates().reset_index(drop=True)

df["sex"] = (df["sex"] == "male").astype(int)
df["smoker"] = (df["smoker"] == "yes").astype(int)
df = pd.get_dummies(df, columns=["region"], drop_first=True, dtype=int)

df["obese"] = (df["bmi"] >= 30).astype(int)
df["smoker_obese"] = df["smoker"] * df["obese"]

X = df.drop(columns="charges")
y = df["charges"]

print(list(X.columns))
print(X.shape)

# 5. Split the data (70% train, 15% validation, 15% test)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(X_train.shape, X_val.shape, X_test.shape)

# 6. Scaling (fit on train only)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# 7. Linear Regression

lr_model = LinearRegression()
lr_model.fit(X_train_s, y_train)

print("Validation R2:", round(r2_score(y_val, lr_model.predict(X_val_s)), 4))

# 8. KNN Regressor: tune k on the validation set

best_r2 = -1
val_scores = []
for k in range(1, 31):
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train_s, y_train)
    r2 = r2_score(y_val, model.predict(X_val_s))
    val_scores.append(r2)
    if r2 > best_r2:
        best_r2 = r2
        best_k = k

print("Best k:", best_k, "Validation R2:", round(best_r2, 4))

plt.plot(range(1, 31), val_scores)
plt.xlabel("k")
plt.ylabel("Validation R2")
plt.show()

knn_model = KNeighborsRegressor(n_neighbors=best_k)
knn_model.fit(X_train_s, y_train)

# 9. Final evaluation on the test set (done once)

models = {
    "Linear Regression": lr_model,
    "KNN Regressor": knn_model
}

rows = []
for name in models:
    pred = models[name].predict(X_test_s)
    rows.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred)
    })

results = pd.DataFrame(rows)
print(results.round(4))

plt.figure(figsize=(10, 4))
for i, name in enumerate(models):
    pred = models[name].predict(X_test_s)
    plt.subplot(1, 2, i + 1)
    plt.scatter(y_test, pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(name)
plt.tight_layout()
plt.show()

# 10. Save the models

os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/insurance_scaler.pkl")
joblib.dump(lr_model, "models/insurance_lr.pkl")
joblib.dump(knn_model, "models/insurance_knn.pkl")
joblib.dump(list(X.columns), "models/insurance_columns.pkl")
