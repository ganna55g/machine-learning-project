# Part A (2/2): Bonus: Ensemble Models and Linear Regression from Scratch

# 1. Install and import

# Requirements: pip install kagglehub numpy pandas matplotlib scikit-learn

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import VotingRegressor, BaggingRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load the data

import kagglehub

path = kagglehub.dataset_download("mirichoi0218/insurance")
df = pd.read_csv(os.path.join(path, "insurance.csv"))

print(df.shape)
print(df.head())

# 3. Preprocessing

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

# 4. Split the data (70% train, 15% validation, 15% test)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(X_train.shape, X_val.shape, X_test.shape)

# 5. Scaling (fit on train only)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# 6. Base models: Linear Regression and KNN

lr_model = LinearRegression()
lr_model.fit(X_train_s, y_train)

print("Validation R2:", round(r2_score(y_val, lr_model.predict(X_val_s)), 4))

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

# 7. Bonus 1: Ensemble models

best_r2 = -1
for n in [50, 100, 200, 300]:
    model = GradientBoostingRegressor(n_estimators=n, max_depth=2, random_state=42)
    model.fit(X_train_s, y_train)
    r2 = r2_score(y_val, model.predict(X_val_s))
    print("n_estimators =", n, "Validation R2 =", round(r2, 4))
    if r2 > best_r2:
        best_r2 = r2
        best_n = n

print("Best n_estimators:", best_n)

boosting_model = GradientBoostingRegressor(n_estimators=best_n, max_depth=2, random_state=42)
boosting_model.fit(X_train_s, y_train)

bagging_model = BaggingRegressor(DecisionTreeRegressor(max_depth=5, random_state=42), n_estimators=50, random_state=42)
bagging_model.fit(X_train_s, y_train)

voting_model = VotingRegressor([
    ("lr", LinearRegression()),
    ("knn", KNeighborsRegressor(n_neighbors=best_k)),
    ("gb", GradientBoostingRegressor(n_estimators=best_n, max_depth=2, random_state=42))
])
voting_model.fit(X_train_s, y_train)

for name, model in [("Boosting", boosting_model), ("Bagging", bagging_model), ("Voting", voting_model)]:
    print(name, "Validation R2:", round(r2_score(y_val, model.predict(X_val_s)), 4))

# 8. Bonus 2: Linear Regression from scratch (NumPy only)

class MyLinearRegression:
    def __init__(self, lr=0.1, epochs=20000):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for i in range(self.epochs):
            error = X @ self.w + self.b - y
            self.w -= self.lr * (X.T @ error) / n_samples
            self.b -= self.lr * error.mean()

    def predict(self, X):
        return np.array(X) @ self.w + self.b

scratch_model = MyLinearRegression(lr=0.1, epochs=20000)
scratch_model.fit(X_train_s, y_train)

print("Validation R2 (scratch):", round(r2_score(y_val, scratch_model.predict(X_val_s)), 4))
print("Validation R2 (sklearn):", round(r2_score(y_val, lr_model.predict(X_val_s)), 4))
print("Max coefficient difference:", np.abs(scratch_model.w - lr_model.coef_).max())

# 9. Final comparison on the test set

models = {
    "Linear Regression": lr_model,
    "KNN Regressor": knn_model,
    "Linear Regression (scratch)": scratch_model,
    "Voting": voting_model,
    "Bagging": bagging_model,
    "Boosting": boosting_model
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

plt.figure(figsize=(15, 8))
for i, name in enumerate(models):
    pred = models[name].predict(X_test_s)
    plt.subplot(2, 3, i + 1)
    plt.scatter(y_test, pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(name)
plt.tight_layout()
plt.show()
