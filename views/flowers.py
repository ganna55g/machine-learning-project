import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import ui

ROOT = Path(__file__).resolve().parent.parent / "image"
sys.path.insert(0, str(ROOT))
from features import IMG_SIZE, extract_features  # noqa: E402

MODELS = ROOT / "models"
EMOJI = {"daisy": "🌼", "dandelion": "🌾", "rose": "🌹", "sunflower": "🌻", "tulip": "🌷"}

# Test accuracies copied from part_b_flowers.ipynb (648 test images)
TEST_ACC = {"Logistic Regression": 0.4753, "KNN": 0.3920, "Voting (LR + KNN)": 0.4707,
            "Logistic Regression (scratch)": 0.4769, "K-Means": 0.3148}


@st.cache_resource
def load():
    names = ["scaler", "pca", "lr_model", "knn_model", "voting_model", "kmeans",
             "cluster_to_label", "class_names"]
    return {n: joblib.load(MODELS / f"{n}.pkl") for n in names}


def render():
    ui.hero("🌸", "Flower Classifier", "Part B · HOG + colour histograms → PCA → LR / KNN / Voting / K-Means")
    if not (MODELS / "pca.pkl").exists():
        ui.need_models("Flower models not found in part_b_flowers/models.")
    m = load()
    classes = m["class_names"]

    tab_pred, tab_res = st.tabs(["🔮 Predict", "📊 Test results"])

    with tab_pred:
        up = st.file_uploader("Upload a flower photo", type=["jpg", "jpeg", "png"])
        if up:
            img = Image.open(up).convert("RGB")
            left, right = st.columns([1, 1], gap="large")
            left.image(img, width="stretch")

            arr = cv2.resize(np.array(img), (IMG_SIZE, IMG_SIZE)).astype("float32") / 255.0
            z = m["pca"].transform(m["scaler"].transform([extract_features(arr)]))

            with right:
                choice = st.radio("Model", ["Voting (LR + KNN)", "Logistic Regression", "KNN", "K-Means"],
                                  horizontal=True)
                if choice == "K-Means":
                    label = classes[m["cluster_to_label"][int(m["kmeans"].predict(z)[0])]]
                    ui.result("Predicted (cluster → label)", f"{EMOJI.get(label, '')} {label}", "info")
                    st.caption("K-Means is unsupervised, so it has no probabilities.")
                else:
                    mdl = {"Voting (LR + KNN)": m["voting_model"], "Logistic Regression": m["lr_model"],
                           "KNN": m["knn_model"]}[choice]
                    p = mdl.predict_proba(z)[0]
                    label = classes[int(np.argmax(p))]
                    ui.result("Predicted flower", f"{EMOJI.get(label, '')} {label}", "info")
                    ui.prob_bars({f"{EMOJI.get(c, '')} {c}": float(v) for c, v in zip(classes, p)})
                st.caption("⚠️ Classic features give ~47% accuracy on this dataset, so treat results as a demo.")
        else:
            st.info("Upload a daisy, dandelion, rose, sunflower or tulip photo.", icon="📷")

    with tab_res:
        df = pd.DataFrame({"Test accuracy": TEST_ACC})
        st.dataframe(df.style.format("{:.1%}").highlight_max(props="background-color:#14532d;color:#fff"), width="stretch")
        st.bar_chart(df)
        st.caption("K-Means silhouette score = 0.042 → clusters overlap heavily.")
