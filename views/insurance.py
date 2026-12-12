import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import ui

MODELS = Path(__file__).resolve().parent.parent / "insurance_regrssion(numerical_data)" / "models"


@st.cache_resource
def load():
    return (joblib.load(MODELS / "scaler.pkl"), joblib.load(MODELS / "columns.pkl"),
            joblib.load(MODELS / "models.pkl"), json.loads((MODELS / "metrics.json").read_text()))


def render():
    ui.hero("🏥", "Medical Insurance Cost", "Part A · Regression — estimate yearly medical charges")
    if not (MODELS / "models.pkl").exists():
        ui.need_models("No trained models yet. Run `python train_insurance.py` once, then refresh.")
    scaler, columns, models, metrics = load()

    tab_pred, tab_res = st.tabs(["🔮 Predict", "📊 Test results"])

    with tab_pred:
        left, right = st.columns([1, 1], gap="large")
        with left:
            age = st.slider("Age", 18, 64, 35)
            bmi = st.slider("BMI", 15.0, 55.0, 27.0, 0.1)
            children = st.slider("Children", 0, 5, 0)
            c1, c2 = st.columns(2)
            sex = c1.radio("Sex", ["female", "male"], horizontal=True)
            smoker = c2.radio("Smoker", ["no", "yes"], horizontal=True)
            region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
            go = st.button("Estimate cost", type="primary", width="stretch")

        with right:
            if go:
                obese = int(bmi >= 30)
                is_smoker = int(smoker == "yes")
                row = {"age": age, "sex": int(sex == "male"), "bmi": bmi, "children": children,
                       "smoker": is_smoker, "region_northwest": int(region == "northwest"),
                       "region_southeast": int(region == "southeast"),
                       "region_southwest": int(region == "southwest"),
                       "obese": obese, "smoker_obese": is_smoker * obese}
                x = scaler.transform(pd.DataFrame([row])[columns])
                preds = {n: float(m.predict(x)[0]) for n, m in models.items()}
                best = min(metrics["models"], key=lambda n: metrics["models"][n]["MAE"])
                ui.result(f"Estimated yearly charges · {best}", f"${preds[best]:,.0f}", "info")
                st.caption("All models")
                top = max(preds.values())
                for n, v in preds.items():
                    ui.prob_bars({f"{n} · ${v:,.0f}": max(v, 0) / top})
                if obese and is_smoker:
                    st.info("Smoker + obese is the highest-risk combination in this data.", icon="💡")
            else:
                st.info("Fill the form on the left and press **Estimate cost**.", icon="👈")

    with tab_res:
        st.caption(f"Evaluated once on the held-out test set ({metrics['n_test']} rows) · "
                   f"best k = {metrics['best_k']} · best n_estimators = {metrics['best_n']}")
        tbl = pd.DataFrame(metrics["models"]).T.round(3)
        st.dataframe(tbl.style.highlight_min(subset=["MAE", "RMSE"], props="background-color:#14532d;color:#fff")
                     .highlight_max(subset=["R2"], props="background-color:#14532d;color:#fff"), width="stretch")
        st.bar_chart(tbl["R2"])
