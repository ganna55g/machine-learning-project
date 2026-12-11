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
