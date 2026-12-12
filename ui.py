"""Shared look & feel helpers for all pages."""
import streamlit as st

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
#MainMenu, footer {visibility: hidden;}

.hero {
  background: linear-gradient(135deg, #7C5CFF 0%, #4F8BFF 55%, #22D3EE 100%);
  border-radius: 20px; padding: 28px 32px; margin-bottom: 22px;
  box-shadow: 0 10px 30px rgba(79, 139, 255, .25);
}
.hero h1 {margin: 0; font-size: 2rem; color: #fff; font-weight: 800;}
.hero p  {margin: 6px 0 0; color: rgba(255,255,255,.9); font-size: 1.02rem;}

.card {
  background: rgba(128,128,160,.12); border: 1px solid rgba(128,128,160,.30); border-radius: 16px;
  padding: 20px 22px; height: 100%;
}
.card h3 {margin: 0 0 6px; font-size: 1.15rem;}
.card .sub {opacity: .7; font-size: .9rem; margin-bottom: 12px;}
.card .big {font-size: 2.2rem; font-weight: 800; line-height: 1.1;}
.card .tag {
  display: inline-block; padding: 2px 10px; border-radius: 99px; font-size: .75rem;
  background: rgba(124,92,255,.22); color: #7C5CFF; margin-right: 6px;
}

.result {
  border-radius: 16px; padding: 22px 26px; margin: 10px 0 16px; text-align: center;
  border: 1px solid rgba(128,128,160,.30); background: rgba(128,128,160,.12);
}
.result .label {opacity: .7; font-size: .85rem; text-transform: uppercase; letter-spacing: .08em;}
.result .value {font-size: 2.6rem; font-weight: 800; margin-top: 4px;}
.result.good {background: linear-gradient(135deg, rgba(34,197,94,.18), rgba(34,197,94,.05)); border-color: rgba(34,197,94,.5);}
.result.bad  {background: linear-gradient(135deg, rgba(239,68,68,.20), rgba(239,68,68,.05)); border-color: rgba(239,68,68,.5);}
.result.info {background: linear-gradient(135deg, rgba(124,92,255,.22), rgba(79,139,255,.07)); border-color: rgba(124,92,255,.55);}

.bar-row {display:flex; align-items:center; gap:10px; margin: 7px 0; font-size:.92rem;}
.bar-name {width: 150px; opacity:.85;}
.bar-track {flex:1; background: rgba(128,128,160,.25); border-radius:99px; height:12px; overflow:hidden;}
.bar-fill {height:100%; border-radius:99px; background: linear-gradient(90deg,#7C5CFF,#22D3EE);}
.bar-fill.top {background: linear-gradient(90deg,#22C55E,#86EFAC);}
.bar-pct {width: 56px; text-align:right; font-variant-numeric: tabular-nums;}

[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,160,.30);}
div.stButton > button[kind="primary"] {
  border-radius: 12px; font-weight: 700; padding: .6rem 1.2rem; border: 0;
  background: linear-gradient(135deg, #7C5CFF, #4F8BFF);
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(emoji, title, subtitle):
    st.markdown(f'<div class="hero"><h1>{emoji} {title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def card(title, subtitle, big, tags=()):
    tag_html = "".join(f'<span class="tag">{t}</span>' for t in tags)
    st.markdown(
        f'<div class="card"><h3>{title}</h3><div class="sub">{subtitle}</div>'
        f'<div class="big">{big}</div><div style="margin-top:10px">{tag_html}</div></div>',
        unsafe_allow_html=True)


def result(label, value, kind="info"):
    st.markdown(f'<div class="result {kind}"><div class="label">{label}</div>'
                f'<div class="value">{value}</div></div>', unsafe_allow_html=True)


def prob_bars(probs: dict):
    """probs: {name: 0..1}; the highest one is highlighted green."""
    top = max(probs, key=probs.get)
    html = ""
    for name, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        cls = "bar-fill top" if name == top else "bar-fill"
        html += (f'<div class="bar-row"><div class="bar-name">{name}</div>'
                 f'<div class="bar-track"><div class="{cls}" style="width:{p*100:.1f}%"></div></div>'
                 f'<div class="bar-pct">{p*100:.1f}%</div></div>')
    st.markdown(html, unsafe_allow_html=True)


def need_models(msg):
    st.warning(msg, icon="⚠️")
    st.stop()
