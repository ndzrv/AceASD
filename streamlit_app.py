"""AceASD: Streamlit version of the Q-CHAT-10 early screening app.

Run locally:   streamlit run streamlit_app.py
Deploy free:   share.streamlit.io -> pick this repo -> main file: streamlit_app.py

Uses the same questions, scoring and SVM model as the Flask app
(see the ``aceasd`` package), so both versions give identical results.
"""

from __future__ import annotations

import html
import json
import time

import pandas as pd
import streamlit as st

from aceasd.predict import ScreeningResult, load_model, predict
from aceasd.report import build_pdf
from aceasd.questions import ICONS, QUESTIONS, TIPS, score_answers
from aceasd.train import METRICS_PATH

st.set_page_config(page_title="AceASD · Early ASD Screening", page_icon="🧩", layout="wide")

N_Q = len(QUESTIONS)
STEP_WELCOME, STEP_PROFILE, STEP_REVIEW, STEP_RESULT = 0, 1, N_Q + 2, N_Q + 3
DISCLAIMER = ("AceASD is a screening aid, not a diagnosis. It does not replace assessment "
              "by a paediatrician, developmental specialist or other qualified medical "
              "professional.")

AVATARS = ["🧒", "👦", "👧", "👶", "🧸", "🐻", "🐰", "🦁"]
OPTION_EMOJI = {
    "Always": "🌟", "Usually": "👍", "Sometimes": "🤏", "Rarely": "🌥️", "Never": "🚫",
    "Very easy": "😄", "Quite easy": "🙂", "Quite difficult": "😕", "Very difficult": "😣",
    "Impossible": "🚫", "Many times a day": "🔥", "A few times a day": "☀️",
    "A few times a week": "📅", "Less than once a week": "🌙", "Very typical": "🗣️",
    "Quite typical": "💬", "Slightly unusual": "🤔", "Very unusual": "❓",
    "My child doesn't speak": "🤐",
}
# What Ace the owl says on each question (index 0-9). {name} = child's name or "your child".
ACE_LINES = [
    "Let's start! Think about how {name} <b>usually</b> behaves, not just on one day.",
    "Nice! There are no right or wrong answers, just what you've noticed.",
    "You're doing great. Not sure? Tap <b>💡 What should I look for?</b>",
    "Pointing is a big one at this age. Go with your first instinct.",
    "Halfway there! 🎉 Take your time.",
    "Try it at home later: look at a toy and see if {name} follows your gaze.",
    "Think about the last few times someone was sad or hurt.",
    "Compare with other children of the same age you know.",
    "Almost done, just two more!",
    "Last one! This one is about staring into space.",
]

# --------------------------------------------------------------------------- styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800;900&display=swap');
:root { --brand:#6d4aff; --brand2:#ff7ab6; --brand3:#2ec5b6; --soft:#efeaff; --ink:#1e1b3a;
        --muted:#6b6889; --line:#e7e3f7; --good:#16a37f; --warn:#f29a1f; --bad:#e5484d;
        --shadow:0 10px 30px -12px rgba(76,52,180,.28); }
html, body, [class*="css"], .stMarkdown, button, input, label { font-family:'Nunito',sans-serif !important; }
.stApp { background: radial-gradient(circle at 0% 0%, #e6dcff 0, transparent 40%),
         radial-gradient(circle at 100% 40%, #ffd9ea 0, transparent 35%),
         radial-gradient(circle at 30% 100%, #ccf5ef 0, transparent 40%), #f7f5ff; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility:hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3rem; max-width: 1160px; }
h1, h2, h3 { color: var(--ink); font-weight: 900 !important; }
@keyframes up { from { opacity:0; transform: translateY(16px); } }
@keyframes pop { 0% { opacity:0; transform: scale(.85); } 70% { transform: scale(1.03); } }
@keyframes bob { 50% { transform: translateY(-7px); } }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes wiggle { 0%,100% { transform: rotate(0); } 25% { transform: rotate(-8deg); } 75% { transform: rotate(8deg); } }
@keyframes float { 0% { transform: translateY(0) rotate(0); } 50% { transform: translateY(-26px) rotate(10deg); } 100% { transform: translateY(0) rotate(0); } }
@keyframes shimmer { to { background-position: 200% center; } }

/* Floating background toys */
.toys span { position:fixed; font-size:34px; opacity:.22; pointer-events:none; z-index:0;
             animation: float 9s ease-in-out infinite; }
.toys span:nth-child(1){ left:2%; top:22%; } .toys span:nth-child(2){ left:4%; top:70%; animation-delay:-3s; }
.toys span:nth-child(3){ right:3%; top:28%; animation-delay:-5s; } .toys span:nth-child(4){ right:5%; top:78%; animation-delay:-1s; }
.toys span:nth-child(5){ left:48%; top:93%; animation-delay:-7s; font-size:26px; }

/* Buttons */
.stButton > button, .stDownloadButton > button { border-radius: 16px; font-weight: 800; padding: .7rem 1.1rem;
  border: 2px solid var(--line); background: #fff; color: var(--ink); transition: all .18s; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--brand); color: var(--brand); transform: translateY(-2px); box-shadow: var(--shadow); }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, var(--brand), #8b6cff) !important; color: #fff !important;
  border: 0 !important; box-shadow: 0 8px 20px -8px var(--brand); }
.stButton > button[kind="primary"]:hover { color:#fff !important; box-shadow: 0 12px 24px -8px var(--brand); }
.stButton > button:disabled { opacity: .45; transform:none; }
.st-key-cta button { font-size:1.15rem; padding: 1rem; background-size: 200% auto !important;
  background-image: linear-gradient(90deg, var(--brand), #9b7bff, var(--brand2), var(--brand)) !important;
  animation: shimmer 4s linear infinite; }
.st-key-cta button p { font-size:1.15rem !important; }

/* Brand + top nav */
.ace-brand { display:flex; align-items:center; gap:10px; font-size:1.45rem; font-weight:900; color:var(--ink); }
.ace-logo { width:40px; height:40px; border-radius:13px; display:grid; place-items:center; color:#fff;
  background:linear-gradient(135deg,var(--brand),var(--brand2)); font-size:1.2rem; animation: wiggle 4s ease-in-out infinite; }
.ace-brand b { color: var(--brand); }
.st-key-topnav [data-testid="stHorizontalBlock"] { align-items:center; }
.st-key-topnav [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] { align-items:flex-end; }
.st-key-topnav [data-testid="stButtonGroup"] { display:flex; justify-content:flex-end; width:auto; }
.st-key-topnav button { border-radius:99px !important; font-weight:800; }
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebar"] { display:none; }

/* Cards */
.card { background:#ffffffee; border:1px solid var(--line); border-radius:24px; padding:26px;
  box-shadow: var(--shadow); margin-bottom:14px; animation: up .5s ease backwards; position:relative; z-index:1; }
.muted { color:var(--muted); }
.chip { display:inline-block; padding:5px 12px; border-radius:99px; font-weight:800; font-size:.82rem;
  background:#ffe3f0; color:#b23a74; }
.pill { display:inline-block; padding:6px 14px; border-radius:99px; font-weight:800; font-size:.85rem;
  background:var(--soft); color:var(--brand); margin:0 6px 6px 0; }
.grad { background:linear-gradient(90deg,var(--brand),var(--brand2),var(--brand)); background-size:200% auto;
  -webkit-background-clip:text; background-clip:text; color:transparent; animation: shimmer 5s linear infinite; }

/* Ace the owl */
.ace { display:flex; gap:12px; align-items:flex-start; margin-bottom:14px; animation: up .5s ease backwards; }
.ace-owl { font-size:44px; line-height:1; flex:none; width:64px; height:64px; display:grid; place-items:center;
  border-radius:50%; background:linear-gradient(135deg,#fff3d6,#ffe0ee); box-shadow: var(--shadow);
  animation: bob 3s ease-in-out infinite; }
.ace-owl.think { animation: wiggle 1s ease-in-out infinite; }
.bubble { background:#fff; border:2px solid var(--line); border-radius:18px; border-top-left-radius:4px;
  padding:12px 16px; font-weight:600; color:var(--ink); box-shadow: var(--shadow); animation: pop .45s ease backwards;
  animation-delay:.15s; position:relative; }
.bubble small { display:block; color:var(--brand); font-weight:900; font-size:.75rem; letter-spacing:.06em; text-transform:uppercase; }

/* Welcome */
.badge-row { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }
.hero-title { font-size: clamp(2.2rem, 4.4vw, 3.4rem); line-height:1.08; font-weight:900; color:var(--ink); margin:.2rem 0 1rem; }
.hero-lead { font-size:1.12rem; color:#3b3759; }
.scene { position:relative; height:360px; border-radius:30px; overflow:hidden;
  background: linear-gradient(160deg, #efe9ff, #ffe6f1 55%, #dcf7f2); box-shadow: var(--shadow); animation: pop .7s ease backwards; }
.scene .sun { position:absolute; width:86px; height:86px; border-radius:50%; right:26px; top:22px;
  background: radial-gradient(circle, #ffe08a, #ffc94d); box-shadow:0 0 60px #ffd76a; animation: bob 6s ease-in-out infinite; }
.scene .hill { position:absolute; bottom:-80px; width:140%; left:-20%; height:200px; border-radius:50%; background:#bfeee6; }
.scene .hill.b { bottom:-110px; left:-50%; background:#d9ccff; }
.scene .kid { position:absolute; left:50%; bottom:150px; transform:translateX(-50%); font-size:92px; animation: bob 3s ease-in-out infinite; }
.scene .orb { position:absolute; left:50%; bottom:66px; width:280px; height:280px; margin-left:-140px; animation: spin 24s linear infinite; }
.scene .orb span { position:absolute; font-size:34px; animation: spin 24s linear infinite reverse; }
.scene .orb span:nth-child(1){ top:0; left:122px } .scene .orb span:nth-child(2){ right:0; top:122px }
.scene .orb span:nth-child(3){ left:0; top:122px } .scene .orb span:nth-child(4){ top:40px; left:24px }
.scene .orb span:nth-child(5){ top:40px; right:24px }
.scene .say { position:absolute; left:18px; bottom:6px; max-width:68%; }
.steps3 { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:10px; }
.step3 { background:#ffffffdd; border:1px solid var(--line); border-radius:22px; padding:18px; box-shadow: var(--shadow);
  transition: transform .2s, box-shadow .2s; animation: up .5s ease backwards; }
.step3:hover { transform: translateY(-6px) rotate(-1deg); }
.step3 .n { width:34px; height:34px; border-radius:50%; display:grid; place-items:center; color:#fff; font-weight:900;
  background:linear-gradient(135deg,var(--brand),var(--brand2)); margin-bottom:8px; }
.step3 .e { font-size:2rem; float:right; }
.stats { display:flex; gap:18px; flex-wrap:wrap; margin-top:14px; color:var(--muted); font-weight:700; }
.stats b { color:var(--ink); font-size:1.2rem; display:block; }

/* Child card (profile) */
.kidcard { text-align:center; border-radius:28px; padding:26px; color:#fff; position:relative; overflow:hidden;
  background: linear-gradient(150deg, var(--brand), #9b7bff 55%, var(--brand2)); box-shadow: 0 18px 40px -16px var(--brand);
  animation: pop .5s ease backwards; }
.kidcard::after { content:""; position:absolute; width:220px; height:220px; border-radius:50%; background:#ffffff22; right:-60px; top:-60px; }
.kidcard .av { display:inline-grid; place-items:center; width:130px; height:130px; border-radius:50%; background:#ffffff33;
  border:4px solid #ffffff88; animation: bob 3s ease-in-out infinite; }
.kidcard .nm { font-size:1.8rem; font-weight:900; margin-top:10px; }
.kidcard .ag { opacity:.9; font-weight:700; }
.kidcard .tags span { display:inline-block; background:#ffffff2e; border-radius:99px; padding:4px 12px; margin:8px 3px 0; font-weight:700; font-size:.85rem; }
.growth { height:10px; border-radius:99px; background:#ffffff40; margin:14px auto 4px; max-width:260px; overflow:hidden; }
.growth span { display:block; height:100%; background:#fff; border-radius:99px; transition: width .4s; }

/* Journey panel */
.jtitle { font-weight:900; color:var(--ink); margin:4px 0 6px; display:flex; justify-content:space-between; }
.jbar { height:10px; border-radius:99px; background:var(--line); overflow:hidden; margin-bottom:12px; }
.jbar span { display:block; height:100%; border-radius:99px; background:linear-gradient(90deg,var(--brand3),var(--brand),var(--brand2)); transition: width .5s; }
.st-key-journey [data-testid="stHorizontalBlock"] { gap:6px !important; }
.st-key-journey button { padding:.35rem .2rem !important; min-height:0; border-radius:14px; }
.st-key-journey button p { font-size:.78rem !important; line-height:1.15; margin:0; }
.st-key-journey button [data-testid="stMarkdownContainer"] p:first-child { font-size:1.35rem !important; }
.st-key-kidchip button { justify-content:flex-start; }

/* Question */
.q-head { display:flex; align-items:center; gap:14px; margin-bottom:10px; }
.q-illus { font-size:2.8rem; width:84px; height:84px; border-radius:24px; display:grid; place-items:center;
  background:linear-gradient(135deg,var(--soft),#d6f6f1); animation:bob 3s ease-in-out infinite; flex:none; }
.q-count { color:var(--muted); font-weight:800; font-size:.9rem; display:block; margin-bottom:4px; }
.q-text { font-size:1.7rem !important; font-weight:900; color:var(--ink); line-height:1.25; margin:0; }
[class*="st-key-qcard_"] { animation: up .45s ease backwards; }
.st-key-answers button { min-height:118px; border-radius:20px; flex-direction:column; transition: all .2s cubic-bezier(.2,.8,.2,1); }
.st-key-answers button [data-testid="stMarkdownContainer"] p { margin:0; font-size:.98rem !important; font-weight:800; line-height:1.2; }
.st-key-answers button [data-testid="stMarkdownContainer"] p:first-child { font-size:2.1rem !important; margin-bottom:6px; transition: transform .2s; }
.st-key-answers button:hover { transform: translateY(-5px) rotate(-1deg); }
.st-key-answers button:hover [data-testid="stMarkdownContainer"] p:first-child { transform: scale(1.18); }
.st-key-answers [data-testid="stColumn"] { animation: up .4s ease backwards; }
.st-key-answers [data-testid="stColumn"]:nth-child(2){animation-delay:.05s} .st-key-answers [data-testid="stColumn"]:nth-child(3){animation-delay:.1s}
.st-key-answers [data-testid="stColumn"]:nth-child(4){animation-delay:.15s} .st-key-answers [data-testid="stColumn"]:nth-child(5){animation-delay:.2s}

/* Let tile buttons wrap their text (Streamlit truncates button labels to one line). */
.st-key-answers button *, .st-key-reviewgrid button *, .st-key-journey button * {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
.st-key-answers button [data-testid="stMarkdownContainer"], .st-key-journey button [data-testid="stMarkdownContainer"] {
  display:flex; flex-direction:column; align-items:center; text-align:center; }
.st-key-reviewgrid button [data-testid="stMarkdownContainer"] { display:flex; flex-direction:column; align-items:flex-start; gap:4px; }
.st-key-reviewgrid button [data-testid="stMarkdownContainer"] p:first-child { font-size:.85rem; color:var(--muted); }
.st-key-reviewgrid button [data-testid="stMarkdownContainer"] p:last-child { font-size:1.02rem; }
/* Review */
.st-key-reviewgrid button { min-height:92px; justify-content:flex-start; text-align:left; border-radius:18px; }
.st-key-reviewgrid button [data-testid="stMarkdownContainer"] p { text-align:left; margin:0; }

/* Result */
.badge { display:inline-block; padding:5px 14px; border-radius:99px; font-weight:900; font-size:.8rem;
  text-transform:uppercase; letter-spacing:.05em; }
.gauge { width:200px; height:200px; position:relative; margin:0 auto; }
.gauge svg { transform:rotate(-90deg); width:100%; height:100%; }
.gauge circle { fill:none; stroke-width:12; stroke-linecap:round; }
.gauge .fg { animation: fillg 1.6s cubic-bezier(.2,.8,.2,1); }
@keyframes fillg { from { stroke-dasharray: 0 100; } }
.g-center { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.g-num { font-size:3rem; font-weight:900; line-height:1; animation: pop .8s ease backwards; animation-delay:.4s; }
.g-center small { color:var(--muted); font-size:.78rem; text-align:center; line-height:1.2; margin-top:4px; }
.segments { display:grid; grid-template-columns:repeat(10,1fr); gap:5px; margin:10px 0; }
.seg { height:26px; border-radius:7px; background:var(--line); position:relative; }
.seg.on { animation: grow .4s backwards; }
@keyframes grow { from { transform: scaleY(0); } }
.seg.cut::after { content:""; position:absolute; left:-4px; top:-6px; bottom:-6px; width:3px; border-radius:2px; background:var(--ink); }
.factor { display:grid; grid-template-columns: 1fr 1.1fr; gap:10px; align-items:center; margin:9px 0; font-weight:700; }
.fbar { height:12px; border-radius:99px; background:var(--line); overflow:hidden; }
.fbar span { display:block; height:100%; border-radius:99px; background:linear-gradient(90deg,var(--brand3),var(--brand));
  animation: barin 1s cubic-bezier(.2,.8,.2,1) backwards; }
@keyframes barin { from { width:0; } }
.timeline { counter-reset:t; list-style:none; padding:0; margin:0; }
.timeline li { counter-increment:t; position:relative; padding:0 0 16px 52px; animation: up .4s ease backwards; }
.timeline li::before { content:counter(t); position:absolute; left:0; top:0; width:36px; height:36px; border-radius:50%;
  display:grid; place-items:center; color:#fff; font-weight:900; background:linear-gradient(135deg,var(--brand),var(--brand2)); }
.timeline b { display:block; } .timeline span { color:var(--muted); }
/* Behaviour map: flip tiles */
.bmap { display:grid; grid-template-columns:repeat(5,1fr); gap:12px; }
.tile { perspective: 800px; height:150px; animation: pop .45s ease backwards; }
.tile .in { position:relative; width:100%; height:100%; transition: transform .6s; transform-style: preserve-3d; cursor:pointer; }
.tile:hover .in { transform: rotateY(180deg); }
.tile .f, .tile .b { position:absolute; inset:0; border-radius:20px; padding:12px; backface-visibility:hidden;
  display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; box-shadow: var(--shadow); }
.tile .f { background:#fff; border:2px solid var(--line); }
.tile .f .ic { font-size:2.1rem; } .tile .f b { font-size:.85rem; line-height:1.15; margin-top:4px; }
.tile .f .st { margin-top:6px; font-size:.72rem; font-weight:900; padding:3px 10px; border-radius:99px; text-transform:uppercase; letter-spacing:.04em; }
.tile.ok .f .st { background:#dcf7ee; color:#0d7a5d; } .tile.flag .f .st { background:#ffe7d6; color:#b6540c; }
.tile.flag .f { border-color:#ffc9a3; }
.tile .b { transform: rotateY(180deg); background:linear-gradient(150deg,var(--brand),#9b7bff); color:#fff; font-weight:700; font-size:.82rem; }
.tile .b small { opacity:.8; font-size:.7rem; } .tile .b strong { font-size:1rem; margin-top:6px; }
[data-testid="stTabs"] button[role="tab"] p { font-weight:800; font-size:1rem; }
.disclaimer { color:var(--muted); font-size:.82rem; margin-top:28px; }

@media (max-width: 760px) {
  .block-container { padding-top: 2.4rem; }
  .q-text { font-size:1.3rem !important; }
  .steps3, .bmap { grid-template-columns:1fr 1fr; }
  .scene { height:300px; } .scene .kid { font-size:70px; bottom:130px; }
  .scene .orb { transform: scale(.8); bottom:40px; } .scene .say { max-width:88%; }
  /* Question first, journey below, on phones */
  .st-key-qlayout > div > [data-testid="stHorizontalBlock"] { flex-direction:column-reverse; }
  .st-key-answers button { min-height:0; flex-direction:row; justify-content:flex-start; }
  .st-key-answers button [data-testid="stMarkdownContainer"] { flex-direction:row; align-items:center; gap:12px; text-align:left; }
  .st-key-answers button [data-testid="stMarkdownContainer"] p:first-child { font-size:1.6rem !important; margin:0; }
  .toys { display:none; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important; transition:none !important; } }
</style>
<div class="toys" aria-hidden="true"><span>🧸</span><span>🎈</span><span>🧩</span><span>⭐</span><span>🪀</span></div>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- state
def init_state() -> None:
    defaults = {"step": STEP_WELCOME, "answers": {}, "return_to_review": False, "result": None,
                "p_name": "", "p_age": 24, "p_sex": "Boy", "p_jaundice": "No", "p_family": "No",
                "p_avatar": AVATARS[0], "celebrated": False}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def bind(field: str) -> dict:
    """Widget kwargs that keep ``p_<field>`` across pages. Streamlit forgets a widget's
    value once it is not rendered, so the widget (``w_<field>``) is seeded from and
    copied back to a persistent key. Deselecting a pill keeps the previous choice."""
    wkey, pkey = f"w_{field}", f"p_{field}"
    if wkey not in st.session_state:
        st.session_state[wkey] = st.session_state[pkey]

    def sync() -> None:
        if st.session_state[wkey] is None:
            st.session_state[wkey] = st.session_state[pkey]
        else:
            st.session_state[pkey] = st.session_state[wkey]
    return {"key": wkey, "on_change": sync}


def go(step: int) -> None:
    st.session_state.step = step


def reset() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]


def child_name(default: str = "your child") -> str:
    return st.session_state.p_name.strip() or default


def personalise(text: str) -> str:
    name = st.session_state.p_name.strip()
    if not name:
        return text
    return (text.replace("your child's", f"{name}'s").replace("your child", name)
            .replace("his/her", "their").replace("s/he wants", "they want").replace("s/he", "they"))


def answer(key: str, idx: int, q_index: int) -> None:
    st.session_state.answers[key] = idx
    if st.session_state.return_to_review:
        st.session_state.return_to_review = False
        go(STEP_REVIEW)
    else:
        go(STEP_PROFILE + 1 + q_index + 1)


def jump_to_question(q_index: int) -> None:
    st.session_state.return_to_review = False
    go(STEP_PROFILE + 1 + q_index)


def edit_question(q_index: int) -> None:
    st.session_state.return_to_review = True
    go(STEP_PROFILE + 1 + q_index)


# --------------------------------------------------------------------------- shared bits
PAGES = ["🧒 Screening", "🧩 About & model"]


def show_page(name: str) -> None:
    st.session_state.nav = name


def top_nav() -> str:
    """Logo on the left, page switcher on the right. Returns the selected page."""
    st.session_state.setdefault("nav", PAGES[0])
    with st.container(key="topnav"):
        c1, c2 = st.columns([1, 1.4])
        c1.markdown('<div class="ace-brand"><span class="ace-logo">A</span>'
                    '<span>Ace<b>ASD</b></span></div>', unsafe_allow_html=True)
        c2.segmented_control("Page", PAGES, key="nav", label_visibility="collapsed")
    # Clicking the selected option again deselects it; treat that as staying put.
    if st.session_state.nav is None:
        st.session_state.nav = PAGES[0]
    return st.session_state.nav


def ace(message: str, mood: str = "", target=st) -> None:
    """Ace the owl, the friendly guide, with a speech bubble."""
    target.markdown(f'<div class="ace"><div class="ace-owl {mood}">🦉</div>'
                    f'<div class="bubble"><small>Ace</small>{message}</div></div>',
                    unsafe_allow_html=True)


def companion_panel(current_q: int | None = None, message: str = "", mood: str = "") -> None:
    """Left-hand panel on the profile, question and review steps: Ace, progress and a
    clickable map of the 10 questions."""
    answers = st.session_state.answers
    done = len(answers)
    ace(message, mood)
    st.markdown(f'<div class="card" style="padding:18px 18px 8px">'
                f'<div class="jtitle"><span>🗺️ Your journey</span><span class="muted">{done}/{N_Q}</span></div>'
                f'<div class="jbar"><span style="width:{done / N_Q * 100:.0f}%"></span></div></div>',
                unsafe_allow_html=True)
    # Colour each stop: answered = mint, current = purple, not yet = white.
    css = []
    for i, q in enumerate(QUESTIONS):
        if i == current_q:
            css.append(f".st-key-j_{q.key} button{{background:linear-gradient(135deg,#6d4aff,#9b7bff)!important;"
                       f"color:#fff!important;border-color:transparent!important;transform:scale(1.06)}}")
        elif q.key in answers:
            css.append(f".st-key-j_{q.key} button{{background:#dcf7ee!important;border-color:#9fe3cf!important;color:#0d7a5d!important}}")
    st.markdown(f"<style>{''.join(css)}</style>", unsafe_allow_html=True)
    with st.container(key="journey"):
        for row in range(2):
            cols = st.columns(5)
            for c in range(5):
                i = row * 5 + c
                q = QUESTIONS[i]
                tick = "✓" if q.key in answers and i != current_q else str(i + 1)
                cols[c].button(f"{ICONS[q.key]}\n\n{tick}", key=f"j_{q.key}", help=q.hint,
                               use_container_width=True, on_click=jump_to_question, args=(i,))
    name = html.escape(child_name("Your child"))
    with st.container(key="kidchip"):
        st.button(f"{st.session_state.p_avatar}  {name} · {st.session_state.p_age} months  ✏️",
                  key="edit_profile", use_container_width=True, on_click=go, args=(STEP_PROFILE,),
                  help="Edit your child's details")


# --------------------------------------------------------------------------- pages
def page_welcome() -> None:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("""
        <div style="animation: up .5s ease backwards">
          <div class="badge-row"><span class="pill">🧩 Q-CHAT-10</span><span class="pill">👶 Ages 12–36 months</span>
            <span class="pill">🔒 Private</span></div>
          <div class="hero-title">Notice the early signs, <span class="grad">sooner.</span></div>
          <p class="hero-lead">Answer 10 quick questions about your toddler's everyday behaviour.
          Our <b>Support Vector Machine</b> model looks for early signs of autism traits and gives you
          a clear, printable summary to discuss with your doctor.</p>
          <div class="stats"><div><b>10</b>questions</div><div><b>~3 min</b>to finish</div>
            <div><b>PDF</b>report to keep</div></div>
        </div>""", unsafe_allow_html=True)
        st.write("")
        consent = st.checkbox("I understand AceASD is a **screening aid, not a medical diagnosis**.")
        with st.container(key="cta"):
            st.button("Let's begin →", type="primary", use_container_width=True,
                      disabled=not consent, on_click=go, args=(STEP_PROFILE,))
        if not consent:
            st.caption("☝️ Tick the box above to start.")
    with right:
        st.markdown("""
        <div class="scene">
          <div class="sun"></div><div class="hill b"></div><div class="hill"></div>
          <div class="orb"><span>🧸</span><span>💬</span><span>👋</span><span>👀</span><span>🎈</span></div>
          <div class="kid">🧒</div>
          <div class="say"><div class="ace"><div class="ace-owl">🦉</div>
            <div class="bubble"><small>Ace</small>Hi, I'm Ace! I'll guide you through 10 quick questions.</div></div></div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <h3 style="margin-top:2rem">How it works</h3>
    <div class="steps3">
      <div class="step3"><span class="e">📝</span><div class="n">1</div><b>Answer 10 questions</b><br>
        <span class="muted">One at a time, with tips on what to look for.</span></div>
      <div class="step3" style="animation-delay:.1s"><span class="e">🧠</span><div class="n">2</div><b>SVM analyses the answers</b><br>
        <span class="muted">Trained on 1,054 real toddler screenings.</span></div>
      <div class="step3" style="animation-delay:.2s"><span class="e">📄</span><div class="n">3</div><b>Get your result &amp; PDF</b><br>
        <span class="muted">See what stood out and what to do next.</span></div>
    </div>""", unsafe_allow_html=True)


def page_profile() -> None:
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        ace("First, tell me a little about your child. Watch the card on the right fill in! ✨")
        st.markdown('<h2 style="margin:.2rem 0 .6rem">About your child</h2>', unsafe_allow_html=True)
        st.text_input("Child's first name or nickname (optional)", max_chars=30,
                      placeholder="e.g. Adam", **bind("name"))
        st.pills("Pick an avatar", AVATARS, **bind("avatar"))
        st.slider("Age (months)", 12, 36, **bind("age"))
        c1, c2, c3 = st.columns(3)
        c1.segmented_control("Sex", ["Boy", "Girl"], **bind("sex"))
        c2.segmented_control("Jaundice at birth?", ["No", "Yes"], **bind("jaundice"))
        c3.segmented_control("Family history of autism?", ["No", "Yes"], **bind("family"),
                             help="Does a parent or sibling have an autism diagnosis?")
        st.write("")
        b1, b2 = st.columns([1, 2.2])
        b1.button("← Back", use_container_width=True, on_click=go, args=(STEP_WELCOME,))
        with b2.container(key="cta"):
            st.button("Start the questions →", type="primary", use_container_width=True,
                      on_click=go, args=(STEP_PROFILE + 1,))
    with right:
        m = st.session_state.p_age
        yrs = f"{m // 12} yr{'s' if m >= 24 else ''}" + (f" {m % 12} m" if m % 12 else "")
        size = 54 + (m - 12) * 1.6  # the avatar "grows" with age
        tags = [f"{'👦' if st.session_state.p_sex == 'Boy' else '👧'} {st.session_state.p_sex}",
                f"🟡 Jaundice: {st.session_state.p_jaundice}",
                f"👪 Family history: {st.session_state.p_family}"]
        st.markdown(f"""
        <div class="kidcard">
          <div class="av"><span style="font-size:{size:.0f}px; line-height:1">{st.session_state.p_avatar}</span></div>
          <div class="nm">{html.escape(child_name("Your child"))}</div>
          <div class="ag">🎂 {m} months · {yrs}</div>
          <div class="growth"><span style="width:{(m - 12) / 24 * 100:.0f}%"></span></div>
          <small style="opacity:.8">12 months ⟶ 36 months</small>
          <div class="tags">{''.join(f'<span>{t}</span>' for t in tags)}</div>
        </div>""", unsafe_allow_html=True)
        st.caption("🔒 These details are only used for this screening and are never stored.")


def page_question(i: int) -> None:
    q = QUESTIONS[i]
    name = html.escape(child_name())
    with st.container(key="qlayout"):
        left, right = st.columns([1, 2.1], gap="large")
        with left:
            companion_panel(i, ACE_LINES[i].format(name=name))
        with right, st.container(key=f"qcard_{q.key}"):
            st.markdown(f"""
            <div class="card">
              <div class="q-head"><div class="q-illus">{ICONS[q.key]}</div>
                <div><span class="q-count">Question {i + 1} of {N_Q}</span><span class="chip">{q.hint}</span></div></div>
              <div class="q-text">{html.escape(personalise(q.text))}</div>
            </div>""", unsafe_allow_html=True)
            with st.expander("💡 What should I look for?"):
                st.write(TIPS[q.key])
            current = st.session_state.answers.get(q.key)
            with st.container(key="answers"):
                cols = st.columns(len(q.options))
                for idx, opt in enumerate(q.options):
                    emoji = "✅" if current == idx else OPTION_EMOJI.get(opt, "•")
                    cols[idx].button(f"{emoji}\n\n{opt}", key=f"{q.key}_{idx}", use_container_width=True,
                                     type="primary" if current == idx else "secondary",
                                     on_click=answer, args=(q.key, idx, i))
            st.write("")
            c1, c2, _ = st.columns([1, 1, 1.4])
            c1.button("← Back", key=f"back_{q.key}", use_container_width=True,
                      on_click=go, args=(st.session_state.step - 1,))
            if current is not None:
                c2.button("Next →", key=f"next_{q.key}", use_container_width=True,
                          on_click=go, args=(st.session_state.step + 1,))


def page_review() -> None:
    missing = [q.key for q in QUESTIONS if q.key not in st.session_state.answers]
    if not missing and not st.session_state.celebrated:
        st.session_state.celebrated = True
        st.toast("All 10 questions answered!", icon="🎉")
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        msg = ("Woohoo, all done! 🎉 Have a quick look, then press <b>Analyse</b>."
               if not missing else f"Almost there! Question {missing[0][1:]} still needs an answer.")
        companion_panel(None, msg)
    with right:
        st.markdown('<div class="card"><div class="q-head"><div class="q-illus">📋</div><div>'
                    '<h2 style="margin:0">Check your answers</h2>'
                    '<span class="muted">Tap any card to change an answer.</span></div></div></div>',
                    unsafe_allow_html=True)
        with st.container(key="reviewgrid"):
            cols = st.columns(2)
            for i, q in enumerate(QUESTIONS):
                a = st.session_state.answers.get(q.key)
                ans = (f"{OPTION_EMOJI.get(q.options[a], '')} **{q.options[a]}**" if a is not None
                       else "⚠️ **Not answered**")
                cols[i % 2].button(f"{ICONS[q.key]}  Q{i + 1} · {q.hint}\n\n{ans}", key=f"rev_{q.key}",
                                   use_container_width=True, on_click=edit_question, args=(i,))
        if missing:
            st.warning(f"Please answer question {missing[0][1:]} before analysing.")
        with st.container(key="cta"):
            clicked = st.button("🔍 Analyse with AceASD", type="primary", use_container_width=True,
                                disabled=bool(missing))
        if clicked:
            ace("Hmm, let me think about this… 🤔", mood="think")
            with st.status("Analysing answers…", expanded=True) as status:
                st.write("🧮 Scoring Q-CHAT-10 answers")
                time.sleep(0.5)
                st.write("🧠 Running the SVM model")
                st.session_state.result = predict(
                    answers=st.session_state.answers, age_months=st.session_state.p_age,
                    sex_male=st.session_state.p_sex == "Boy",
                    jaundice=st.session_state.p_jaundice == "Yes",
                    family_asd=st.session_state.p_family == "Yes")
                time.sleep(0.6)
                st.write("📄 Preparing your results")
                time.sleep(0.4)
                status.update(label="Done!", state="complete")
            go(STEP_RESULT)
            st.rerun()


def result_pdf(r: ScreeningResult) -> bytes:
    return build_pdf(r, st.session_state.answers, child_name=st.session_state.p_name,
                     age_months=st.session_state.p_age, sex=st.session_state.p_sex,
                     jaundice=st.session_state.p_jaundice, family_asd=st.session_state.p_family)


def page_result() -> None:
    r: ScreeningResult = st.session_state.result
    if r is None:
        go(STEP_WELCOME)
        st.rerun()
    color = {"Low": "var(--good)", "Medium": "var(--warn)", "High": "var(--bad)"}[r.risk_level]
    pct = round(r.probability * 100)
    who = html.escape(st.session_state.p_name.strip())
    whose = f"{who}'s" if who else "Your child's"
    if r.asd_traits:
        title = "Early signs of autism traits detected"
        body = (f"{whose} answers show a pattern often seen in children with autism. <b>This is not a "
                "diagnosis.</b> Many children with these signs do not have autism, but a developmental "
                "assessment is recommended so you can get clear answers and early support if needed.")
        say = ("Thank you for taking the time. Seeing a doctor early is the best next step, "
               "and you're already on it. 💜")
    else:
        title = "No significant autism traits detected"
        body = (f"{whose} answers do not show the pattern usually linked to autism right now. Keep watching "
                "their development and screen again in a few months. Trust your instincts: if you're "
                "worried, talk to a professional.")
        say = "Thanks for checking in! Keep enjoying playtime, and come back in a few months. 🌱"
        if r.qchat_flag:
            body += ("<br><br><b>Please note:</b> the Q-CHAT-10 score is above the referral cut-off, so "
                     "this result is borderline. We still recommend discussing it with your doctor.")

    left, right = st.columns([1, 1.7], gap="large")
    with left:
        st.markdown(f"""
        <div class="card" style="text-align:center">
          <div class="gauge">
            <svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="52" stroke="var(--line)"/>
              <circle class="fg" cx="60" cy="60" r="52" pathLength="100" stroke="{color}"
                      style="stroke-dasharray:{pct} 100"/></svg>
            <div class="g-center"><span class="g-num" style="color:{color}">{pct}%</span>
              <small>likelihood of<br>ASD traits</small></div>
          </div>
          <span class="badge" style="margin-top:10px; color:{color}; background:color-mix(in srgb, {color} 15%, transparent)">
            {r.risk_level} likelihood</span>
        </div>""", unsafe_allow_html=True)
        ace(say)
    with right:
        st.markdown(f"""
        <div class="card" style="border-top:6px solid {color}">
          <span class="muted" style="font-weight:800">{st.session_state.p_avatar} Screening result for {who or "your child"}</span>
          <h2 style="margin:.3rem 0 .6rem">{title}</h2>
          <p>{body}</p>
        </div>""", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        safe_name = "".join(ch for ch in st.session_state.p_name if ch.isalnum()) or "child"
        with c1.container(key="cta"):
            st.download_button("📄 Download PDF report", result_pdf(r),
                               file_name=f"AceASD_report_{safe_name}.pdf", mime="application/pdf",
                               use_container_width=True, type="primary")
        c2.button("↺ Start a new screening", use_container_width=True, on_click=reset)

    t_map, t_score, t_next, t_ans = st.tabs(["🗺️ Behaviour map", "📊 Score & factors",
                                              "🧭 Next steps", "📝 Your answers"])
    with t_map:
        st.caption("Each tile is one behaviour area. **Hover or tap a tile** to flip it and see the answer you gave.")
        items = score_answers(st.session_state.answers)
        tiles = []
        for n, q in enumerate(QUESTIONS):
            flagged = items[q.key] == 1
            given = q.options[st.session_state.answers[q.key]]
            tiles.append(
                f'<div class="tile {"flag" if flagged else "ok"}" tabindex="0" style="animation-delay:{n * 60}ms">'
                f'<div class="in"><div class="f"><span class="ic">{ICONS[q.key]}</span><b>{q.hint}</b>'
                f'<span class="st">{"Worth discussing" if flagged else "Typical"}</span></div>'
                f'<div class="b"><small>Q{n + 1} · You answered</small><strong>{OPTION_EMOJI.get(given, "")} {html.escape(given)}</strong></div>'
                f'</div></div>')
        st.markdown(f'<div class="bmap">{"".join(tiles)}</div>', unsafe_allow_html=True)

    with t_score:
        segs = "".join(
            f'<span class="seg {"on" if i < r.qchat_score else ""} {"cut" if i == 3 else ""}" '
            f'style="{"background:" + color + ";" if i < r.qchat_score else ""} animation-delay:{300 + i * 70}ms"></span>'
            for i in range(10))
        flag = "Above" if r.qchat_flag else "Below"
        if r.factors:
            factors = "".join(
                f'<div class="factor"><span>{ICONS[f["key"]]} {f["label"]}</span>'
                f'<span class="fbar"><span style="width:{round(f["weight"] * 100)}%; animation-delay:{300 + n * 90}ms"></span></span></div>'
                for n, f in enumerate(r.factors))
        else:
            factors = '<p>🎉 No behaviour areas were flagged in this screening.</p>'
        c1, c2 = st.columns(2)
        c1.markdown(f"""<div class="card"><h3 style="margin-top:0">📊 Q-CHAT-10 score</h3>
            <span style="font-size:2.4rem; font-weight:900">{r.qchat_score}</span><span class="muted"> / 10 · {flag} cut-off</span>
            <div class="segments">{segs}</div>
            <small class="muted">A score above 3 usually means a referral for assessment is suggested.
            The marker shows the cut-off.</small></div>""", unsafe_allow_html=True)
        c2.markdown(f"""<div class="card"><h3 style="margin-top:0">🔎 What influenced the result</h3>
            <small class="muted">Flagged areas, ranked by how much the model relies on them.</small>
            {factors}</div>""", unsafe_allow_html=True)

    with t_next:
        if r.asd_traits or r.qchat_flag:
            steps = [("Book a check-up", "See your paediatrician or family doctor and show them the PDF report."),
                     ("Ask for a referral", "Request an assessment by a developmental specialist or a multidisciplinary team."),
                     ("Start supporting now", "You don't need a diagnosis to begin play-based activities, talking and shared reading.")]
        else:
            steps = [("Keep up routine check-ups", "Developmental reviews help spot changes early."),
                     ("Screen again later", "Repeat AceASD every few months until age 3, or sooner if something changes.")]
        steps.append(("Keep notes", "Write down examples of behaviours you notice, to share with professionals."))
        lis = "".join(f'<li style="animation-delay:{n * 80}ms"><b>{t}</b><span>{d}</span></li>'
                      for n, (t, d) in enumerate(steps))
        st.markdown(f'<div class="card"><ol class="timeline">{lis}</ol></div>', unsafe_allow_html=True)

    with t_ans:
        items = score_answers(st.session_state.answers)
        rows = [{"#": n + 1, "Question": personalise(q.text),
                 "Your answer": q.options[st.session_state.answers[q.key]],
                 "Flagged": "⚠️ Yes" if items[q.key] else "—"} for n, q in enumerate(QUESTIONS)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.button("✏️ Change an answer", on_click=go, args=(STEP_REVIEW,),
                  help="Go back to the review screen, then analyse again.")

    st.caption(f"Prediction by the **{r.model_name}** model using Q-CHAT-10 answers plus age, sex, "
               "jaundice and family history.")
    st.button("📊 How accurate is the model? See About & model →", use_container_width=True,
              on_click=show_page, args=(PAGES[1],))


def page_about() -> None:
    back = ("← Back to your result" if st.session_state.step == STEP_RESULT
            else "← Back to the screening")
    st.button(back, on_click=show_page, args=(PAGES[0],))
    st.title("🧩 About AceASD")
    st.write("AceASD helps parents notice early signs of autism spectrum disorder (ASD) in toddlers "
             "aged 12–36 months using the 10-item **Quantitative Checklist for Autism in Toddlers "
             "(Q-CHAT-10)** from the Autism Research Centre, University of Cambridge (Allison et al., 2012).")
    st.markdown("""
**How it works**
1. Each answer becomes a 0/1 item score using the official Q-CHAT-10 rules. For questions 1–9,
   "Sometimes / Rarely / Never"-type answers score 1. Question 10 is reversed.
2. The 10 item scores, plus age, sex, jaundice and family history, are scaled and go to a
   **Support Vector Machine (SVM)**. Its calibrated probability is the likelihood shown on the result.
   SVM was chosen after comparing it with Random Forest and k-Nearest Neighbours (table below).
3. The standard Q-CHAT-10 total and its referral cut-off (above 3) are shown alongside.

**Limitations:** AceASD is not a diagnostic tool. Screening tools give false positives and false
negatives, and the model is only as good as its training data.
""")
    if not METRICS_PATH.exists():
        load_model()
    m = json.loads(METRICS_PATH.read_text())
    st.subheader("🌳 Current model")
    st.write(f"**{m['selected_model']}**, trained on {m['n_samples']} records from the {m['data_source']}.")
    if "synthetic" in m["data_source"]:
        st.warning("This model was trained on **synthetic demonstration data**. Retrain on a real, "
                   "validated dataset before relying on it.")
    def pct(x):
        return round(x * 100, 2)
    rows = [{"Model": ("⭐ " if n == m["selected_model"] else "") + n,
             "Accuracy (%)": pct(v["cv"]["accuracy"]["mean"]), "± SD": pct(v["cv"]["accuracy"]["std"]),
             "Precision (%)": pct(v["cv"]["precision"]["mean"]), "Recall (%)": pct(v["cv"]["recall"]["mean"]),
             "F1 (%)": pct(v["cv"]["f1"]["mean"]), "AUC": round(v["cv"]["roc_auc"]["mean"], 3)}
            for n, v in m["models"].items()]
    b = m["qchat_rule_baseline"]
    rows.append({"Model": "Q-CHAT-10 rule (>3)", "Accuracy (%)": pct(b["accuracy"]), "± SD": None,
                 "Precision (%)": pct(b["precision"]), "Recall (%)": pct(b["recall_sensitivity"]),
                 "F1 (%)": pct(b["f1"]), "AUC": None})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("⭐ marks the deployed model. All models were evaluated with 10-fold stratified "
               "cross-validation on the same data. In this public dataset the label was created with "
               "the Q-CHAT-10 rule (score > 3), so the rule scores 100% by definition; the models "
               "learn this screening rule from the data.")

    imp = m.get("feature_importances") or {}
    if imp:
        st.subheader(f"🔎 What the {m['selected_model']} pays most attention to")
        labels = {q.key: f"{ICONS[q.key]} {q.hint}" for q in QUESTIONS}
        labels.update({"Age_Mons": "🎂 Age", "Sex": "🚻 Sex", "Jaundice": "🟡 Jaundice",
                       "Family_mem_with_ASD": "👪 Family history"})
        df = (pd.DataFrame({"Feature": [labels.get(k, k) for k in imp],
                            "Importance (%)": [v * 100 for v in imp.values()]})
              .sort_values("Importance (%)", ascending=False))
        st.bar_chart(df, x="Feature", y="Importance (%)", horizontal=True, sort="-Importance (%)",
                     color="#6d4aff")


# --------------------------------------------------------------------------- main
def main() -> None:
    init_state()
    page = top_nav()

    if page == PAGES[1]:
        page_about()
    else:
        step = st.session_state.step
        if step == STEP_WELCOME:
            page_welcome()
        elif step == STEP_PROFILE:
            page_profile()
        elif STEP_PROFILE < step < STEP_REVIEW:
            page_question(step - STEP_PROFILE - 1)
        elif step == STEP_REVIEW:
            page_review()
        else:
            page_result()

    st.markdown(f'<p class="disclaimer">🩺 <b>{DISCLAIMER.split(".")[0]}.</b>'
                f'{DISCLAIMER[len(DISCLAIMER.split(".")[0]) + 1:]}</p>', unsafe_allow_html=True)


main()
