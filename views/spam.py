import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import ui

ROOT = Path(__file__).resolve().parent.parent / "YouTube-Comment-Spam-Detector"
sys.path.insert(0, str(ROOT))
import text_utils  # noqa: E402  (needed to unpickle ScratchLogReg + clean_text)

MODELS = ROOT / "models"
FILES = {"Voting (soft)": "voting.joblib", "Stacking": "stacking.joblib",
         "Logistic Regression": "logistic_regression.joblib", "Linear SVM": "linear_svm.joblib",
         "LR from scratch (NumPy)": "lr_from_scratch.joblib"}
EXAMPLES = {"Spam": "Check out my channel and subscribe!!! www.free-money.com",
            "Normal": "I love this song, it brings back so many memories"}


@st.cache_resource
def load(name):
    return joblib.load(MODELS / FILES[name])


def render():
    ui.hero("💬", "YouTube Spam Detector", "Part C · Text classification with TF-IDF")
    if not (MODELS / "results.json").exists():
        ui.need_models("No trained models found in part_c_spam/models.")
    results = json.loads((MODELS / "results.json").read_text())

    tab_pred, tab_res = st.tabs(["🔮 Predict", "📊 Test results"])

    with tab_pred:
        name = st.selectbox("Model", list(FILES))
        c1, c2 = st.columns(2)
        if c1.button("Try a spam example", width="stretch"):
            st.session_state["spam_text"] = EXAMPLES["Spam"]
        if c2.button("Try a normal example", width="stretch"):
            st.session_state["spam_text"] = EXAMPLES["Normal"]
        text = st.text_area("Type a YouTube comment", key="spam_text", height=120)

        if st.button("Predict", type="primary", width="stretch"):
            if not text.strip():
                st.warning("Please type a comment first.")
            else:
                model = load(name)
                pred = int(model.predict([text])[0])
                if hasattr(model, "predict_proba"):
                    p = float(model.predict_proba([text])[0][1])
                else:
                    p = None
                ui.result("Prediction", "🚫 SPAM" if pred else "✅ Not spam", "bad" if pred else "good")
                if p is not None:
                    ui.prob_bars({"Spam": p, "Not spam": 1 - p})
                else:
                    st.caption(f"SVM decision score: {model.decision_function([text])[0]:+.3f} (> 0 = spam)")
                st.caption(f"After cleaning: `{text_utils.clean_text(text) or '(empty)'}`")

    with tab_res:
        st.caption(f"Vocabulary: {results['vocab_size']} · train/val/test = "
                   f"{results['n_train']}/{results['n_val']}/{results['n_test']}")
        rows = [{"Model": k, "Accuracy": v["accuracy"], "Spam precision": v["report"]["spam"]["precision"],
                 "Spam recall": v["report"]["spam"]["recall"], "Spam F1": v["report"]["spam"]["f1-score"]}
                for k, v in results["models"].items()]
        df = pd.DataFrame(rows).set_index("Model")
        st.dataframe(df.style.format("{:.3f}").highlight_max(props="background-color:#14532d;color:#fff"), width="stretch")
        pick = st.selectbox("Confusion matrix for", list(results["models"]))
        st.dataframe(pd.DataFrame(results["models"][pick]["confusion_matrix"],
                                  index=["true ham", "true spam"], columns=["pred ham", "pred spam"]),
                     width="stretch")
