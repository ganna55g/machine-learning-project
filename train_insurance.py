"""Part A: train the insurance models and save everything the GUI needs.

Run once:   python train_insurance.py            (downloads data with kagglehub)
or:         python train_insurance.py path/to/insurance.csv
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

OUT = Path(__file__).resolve().parent / "insurance_regrssion(numerical_data)" / "models"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- 1. load ----------
if len(sys.argv) > 1:
    csv_path = Path(sys.argv[1])
else:
    import kagglehub
    csv_path = Path(kagglehub.dataset_download("mirichoi0218/insurance")) / "insurance.csv"
df = pd.read_csv(csv_path)

# ---------- 2. preprocessing (same as the notebook) ----------
df = df.drop_duplicates().reset_index(drop=True)
df["sex"] = (df["sex"] == "male").astype(int)
df["smoker"] = (df["smoker"] == "yes").astype(int)
df = pd.get_dummies(df, columns=["region"], drop_first=True, dtype=int)
df["obese"] = (df["bmi"] >= 30).astype(int)
df["smoker_obese"] = df["smoker"] * df["obese"]
X, y = df.drop(columns="charges"), df["charges"]

# ---------- 3. split 70/15/15 + scale ----------
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42)
scaler = StandardScaler().fit(X_train)
Xtr, Xva, Xte = (scaler.transform(a) for a in (X_train, X_val, X_test))

# ---------- 4. models ----------
lr = LinearRegression().fit(Xtr, y_train)

best_k = max(range(1, 31), key=lambda k: r2_score(
    y_val, KNeighborsRegressor(n_neighbors=k).fit(Xtr, y_train).predict(Xva)))
knn = KNeighborsRegressor(n_neighbors=best_k).fit(Xtr, y_train)

best_n = max([50, 100, 200, 300], key=lambda n: r2_score(
    y_val, GradientBoostingRegressor(n_estimators=n, max_depth=2, random_state=42)
    .fit(Xtr, y_train).predict(Xva)))
boosting = GradientBoostingRegressor(n_estimators=best_n, max_depth=2, random_state=42).fit(Xtr, y_train)
bagging = BaggingRegressor(DecisionTreeRegressor(max_depth=5, random_state=42),
                           n_estimators=50, random_state=42).fit(Xtr, y_train)
voting = VotingRegressor([("lr", LinearRegression()),
                          ("knn", KNeighborsRegressor(n_neighbors=best_k)),
                          ("gb", GradientBoostingRegressor(n_estimators=best_n, max_depth=2,
                                                           random_state=42))]).fit(Xtr, y_train)

models = {"Linear Regression": lr, "KNN": knn, "Bagging": bagging,
          "Boosting": boosting, "Voting": voting}

# ---------- 5. evaluate once on test + save ----------
metrics = {}
for name, m in models.items():
    p = m.predict(Xte)
    metrics[name] = {"MAE": float(mean_absolute_error(y_test, p)),
                     "RMSE": float(np.sqrt(mean_squared_error(y_test, p))),
                     "R2": float(r2_score(y_test, p))}
    print(f"{name:18s} MAE={metrics[name]['MAE']:.0f}  R2={metrics[name]['R2']:.3f}")

joblib.dump(scaler, OUT / "scaler.pkl")
joblib.dump(list(X.columns), OUT / "columns.pkl")
joblib.dump(models, OUT / "models.pkl")
(OUT / "metrics.json").write_text(json.dumps(
    {"best_k": int(best_k), "best_n": int(best_n), "n_test": len(y_test), "models": metrics}, indent=2))
print("Saved to", OUT)
