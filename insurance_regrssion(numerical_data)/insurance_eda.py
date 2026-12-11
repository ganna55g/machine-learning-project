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
