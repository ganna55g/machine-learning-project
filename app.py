import streamlit as st

import ui
from views import flowers, home, insurance, spam

st.set_page_config(page_title="ML Project", page_icon="🧠", layout="wide")
ui.inject_css()

PAGES = {"🏠  Home": home, "🏥  Insurance (A)": insurance,
         "🌸  Flowers (B)": flowers, "💬  Spam (C)": spam}

with st.sidebar:
    st.markdown("## 🧠 ML Project")
    choice = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("A · Regression\n\nB · Image classification\n\nC · Text classification")

PAGES[choice].render()
