import json
from pathlib import Path

import streamlit as st

import ui

ROOT = Path(__file__).resolve().parent.parent


def _insurance():
    p = ROOT / "insurance_regrssion(numerical_data)" / "models" / "metrics.json"
    if not p.exists():
        return "—", "Run train_insurance.py"
    ms = json.loads(p.read_text())["models"]
    best = max(ms, key=lambda n: ms[n]["R2"])
    return f"R² {ms[best]['R2']:.2f}", f"Best: {best}"


def _spam():
    r = json.loads((ROOT / "YouTube-Comment-Spam-Detector" / "models" / "results.json").read_text())["models"]
    best = max(r, key=lambda n: r[n]["accuracy"])
    return f"{r[best]['accuracy']:.1%}", f"Best: {best}"


def render():
    ui.hero("🧠", "Machine Learning Project", "Three tasks, three data types — one app.")
    a_big, a_sub = _insurance()
    s_big, s_sub = _spam()
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        ui.card("🏥 Part A · Insurance", a_sub, a_big, ["Regression", "Tabular"])
    with c2:
        ui.card("🌸 Part B · Flowers", "Best: Logistic Regression (scratch ≈ sklearn)", "47.7%",
                ["Classification", "Images"])
    with c3:
        ui.card("💬 Part C · Spam", s_sub, s_big, ["Classification", "Text"])

    st.markdown("### How it works")
    st.markdown("""
- **Same recipe everywhere:** 70 / 15 / 15 split, tune on validation, test **once**.
- **Bonus in every part:** ensemble models + an algorithm written from scratch with NumPy.
- Use the **sidebar** to open a part, try the models live, and see the test results.
""")
