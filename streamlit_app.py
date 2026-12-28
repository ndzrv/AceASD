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
from aceasd.questions import ICONS, QUESTIONS, TIPS
from aceasd.train import METRICS_PATH

st.set_page_config(page_title="AceASD · Early ASD Screening", page_icon="🧩",
                   layout="centered")

N_Q = len(QUESTIONS)
STEP_WELCOME, STEP_PROFILE, STEP_REVIEW, STEP_RESULT = 0, 1, N_Q + 2, N_Q + 3
DISCLAIMER = ("AceASD is a screening aid, not a diagnosis. It does not replace assessment "
              "by a paediatrician, developmental specialist or other qualified medical "
              "professional.")

# --------------------------------------------------------------------------- styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800;900&display=swap');
:root { --brand:#6d4aff; --brand2:#ff7ab6; --brand3:#2ec5b6; --soft:#efeaff; --ink:#1e1b3a;
        --muted:#6b6889; --line:#e7e3f7; --good:#16a37f; --warn:#f29a1f; --bad:#e5484d; }
html, body, [class*="css"], .stMarkdown, button, input, label { font-family:'Nunito',sans-serif !important; }
.stApp { background: radial-gradient(circle at 0% 0%, #e6dcff 0, transparent 40%),
         radial-gradient(circle at 100% 40%, #ffd9ea 0, transparent 35%),
         radial-gradient(circle at 30% 100%, #ccf5ef 0, transparent 40%), #f7f5ff; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility:hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.2rem; max-width: 780px; }
h1, h2, h3 { color: var(--ink); font-weight: 900 !important; }

/* Buttons */
.stButton > button { border-radius: 14px; font-weight: 800; padding: .7rem 1.1rem;
  border: 2px solid var(--line); background: #fff; color: var(--ink); transition: all .15s; }
.stButton > button:hover { border-color: var(--brand); color: var(--brand); transform: translateX(3px); }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, var(--brand), #8b6cff) !important; color: #fff !important;
  border: 0 !important; box-shadow: 0 8px 20px -8px var(--brand); }
.stButton > button[kind="primary"]:hover { transform: translateY(-2px); color:#fff !important; }
.stButton > button:disabled { opacity: .45; }
div[data-testid="stProgress"] > div > div > div > div {
  background: linear-gradient(90deg, var(--brand3), var(--brand), var(--brand2)); }

/* Cards & bits */
.ace-brand { display:flex; align-items:center; gap:10px; font-size:1.4rem; font-weight:900; color:var(--ink); }
.ace-logo { width:38px; height:38px; border-radius:12px; display:grid; place-items:center; color:#fff;
  background:linear-gradient(135deg,var(--brand),var(--brand2)); font-size:1.2rem; }
.ace-brand b { color: var(--brand); }
/* Top navigation (replaces the sidebar) */
.st-key-topnav [data-testid="stHorizontalBlock"] { align-items:center; }
.st-key-topnav [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] { align-items:flex-end; }
.st-key-topnav [data-testid="stButtonGroup"] { display:flex; justify-content:flex-end; width:auto; }
.st-key-topnav button { border-radius:99px !important; font-weight:800; }
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebar"] { display:none; }
.card { background:#ffffffee; border:1px solid var(--line); border-radius:22px; padding:26px;
  box-shadow:0 10px 30px -12px rgba(76,52,180,.25); margin-bottom:14px; animation: up .45s ease; }
@keyframes up { from { opacity:0; transform: translateY(14px); } }
@keyframes bob { 50% { transform: translateY(-7px); } }
@keyframes spin { to { transform: rotate(360deg); } }
.hero { text-align:center; }
.hero-art { position:relative; width:170px; height:170px; margin:0 auto 10px; }
.hero-face { position:absolute; inset:36px; border-radius:50%; display:grid; place-items:center; font-size:56px;
  background:linear-gradient(135deg,var(--soft),#ffe0ee); animation:bob 3s ease-in-out infinite; }
.orbit { position:absolute; inset:0; animation:spin 20s linear infinite; font-size:26px; }
.orbit span { position:absolute; }
.orbit span:nth-child(1){top:0;left:72px} .orbit span:nth-child(2){right:0;top:68px}
.orbit span:nth-child(3){bottom:0;left:72px} .orbit span:nth-child(4){left:0;top:68px}
.grad { background:linear-gradient(90deg,var(--brand),var(--brand2)); -webkit-background-clip:text;
  background-clip:text; color:transparent; }
.features { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin-top:18px; }
.feature { background:var(--soft); border-radius:16px; padding:14px; }
.feature span { font-size:1.6rem; display:block; } .feature small { color:var(--muted); }
.q-head { display:flex; align-items:center; gap:14px; margin-bottom:10px; }
.q-illus { font-size:2.6rem; width:76px; height:76px; border-radius:22px; display:grid; place-items:center;
  background:linear-gradient(135deg,var(--soft),#d6f6f1); animation:bob 3s ease-in-out infinite; flex:none; }
.chip { display:inline-block; padding:5px 12px; border-radius:99px; font-weight:800; font-size:.82rem;
  background:#ffe3f0; color:#b23a74; }
.q-count { color:var(--muted); font-weight:700; font-size:.9rem; display:block; margin-bottom:4px; }
.q-text { font-size:1.55rem !important; font-weight:900; color:var(--ink); line-height:1.3; margin:0; }
/* Answer buttons: left-aligned, numbered */
.st-key-answers .stButton > button { justify-content:flex-start; padding:.85rem 1.2rem; font-size:1.05rem; }
.st-key-answers .stButton > button p { font-size:1.05rem; font-weight:800; }
.muted { color:var(--muted); }
.badge { display:inline-block; padding:5px 14px; border-radius:99px; font-weight:900; font-size:.8rem;
  text-transform:uppercase; letter-spacing:.05em; }
.gauge { width:170px; height:170px; position:relative; margin:0 auto; }
.gauge svg { transform:rotate(-90deg); width:100%; height:100%; }
.gauge circle { fill:none; stroke-width:12; stroke-linecap:round; }
.gauge .fg { animation: fillg 1.4s cubic-bezier(.2,.8,.2,1); }
@keyframes fillg { from { stroke-dasharray: 0 100; } }
.g-center { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.g-num { font-size:2.6rem; font-weight:900; line-height:1; }
.g-center small { color:var(--muted); font-size:.75rem; text-align:center; line-height:1.2; margin-top:4px; }
.segments { display:grid; grid-template-columns:repeat(10,1fr); gap:5px; margin:10px 0; }
.seg { height:24px; border-radius:7px; background:var(--line); position:relative; }
.seg.on { animation: grow .4s backwards; }
@keyframes grow { from { transform: scaleY(0); } }
.seg.cut::after { content:""; position:absolute; left:-4px; top:-6px; bottom:-6px; width:3px; border-radius:2px; background:var(--ink); }
.factor { display:grid; grid-template-columns: 1fr 1.1fr auto; gap:10px; align-items:center; margin:8px 0; font-weight:700; }
.fbar { height:12px; border-radius:99px; background:var(--line); overflow:hidden; }
.fbar span { display:block; height:100%; border-radius:99px; background:linear-gradient(90deg,var(--brand3),var(--brand));
  animation: barin 1s cubic-bezier(.2,.8,.2,1) backwards; }
@keyframes barin { from { width:0; } }
.fval { color:var(--muted); font-size:.8rem; }
.timeline { counter-reset:t; list-style:none; padding:0; margin:0; }
.timeline li { counter-increment:t; position:relative; padding:0 0 14px 48px; }
.timeline li::before { content:counter(t); position:absolute; left:0; top:0; width:34px; height:34px; border-radius:50%;
  display:grid; place-items:center; color:#fff; font-weight:900; background:linear-gradient(135deg,var(--brand),var(--brand2)); }
.timeline b { display:block; } .timeline span { color:var(--muted); }
.disclaimer { color:var(--muted); font-size:.82rem; margin-top:28px; }
@media (max-width:560px) { .q-text{font-size:1.25rem !important} .factor{grid-template-columns:1fr auto} .factor .fbar{grid-column:1/-1;grid-row:2} }
@media (prefers-reduced-motion: reduce) { * { animation:none !important; } }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- state
def init_state() -> None:
    defaults = {"step": STEP_WELCOME, "answers": {}, "return_to_review": False, "result": None,
                "p_name": "", "p_age": 24, "p_sex": "Boy", "p_jaundice": "No", "p_family": "No"}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def bind(field: str) -> dict:
    """Widget kwargs that keep ``p_<field>`` across pages. Streamlit forgets a widget's
    value once it is not rendered, so the widget (``w_<field>``) is seeded from and
    copied back to a persistent key."""
    wkey, pkey = f"w_{field}", f"p_{field}"
    if wkey not in st.session_state:
        st.session_state[wkey] = st.session_state[pkey]

    def sync() -> None:
        st.session_state[pkey] = st.session_state[wkey]
    return {"key": wkey, "on_change": sync}


def go(step: int) -> None:
    st.session_state.step = step


def reset() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]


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


def edit_question(q_index: int) -> None:
    st.session_state.return_to_review = True
    go(STEP_PROFILE + 1 + q_index)


# --------------------------------------------------------------------------- pages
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


def header() -> None:
    step = st.session_state.step
    if STEP_PROFILE <= step <= STEP_REVIEW:
        done = len(st.session_state.answers)
        if step == STEP_PROFILE:
            label = "About your child"
        elif step == STEP_REVIEW:
            label = "Review your answers"
        else:
            label = f"Question {step - STEP_PROFILE} of {N_Q}"
        st.progress(done / N_Q, text=f"**{label}** · {done}/{N_Q} answered")


def page_welcome() -> None:
    st.markdown("""
    <div class="card hero">
      <div class="hero-art"><div class="orbit"><span>🧸</span><span>👋</span><span>💬</span><span>👀</span></div>
        <div class="hero-face">🧒</div></div>
      <h1 style="margin:0">Notice the early signs, <span class="grad">sooner.</span></h1>
      <p style="font-size:1.05rem">AceASD guides you through the <b>Q-CHAT-10</b> checklist: 10 simple
      questions about your toddler's everyday behaviour. A <b>Support Vector Machine (SVM)</b> machine-learning model
      then looks at your answers for early signs of autism traits.</p>
      <div class="features">
        <div class="feature"><span>⏱️</span><b>About 3 minutes</b><br><small>One question at a time</small></div>
        <div class="feature"><span>👶</span><b>12–36 months</b><br><small>Designed for toddlers</small></div>
        <div class="feature"><span>🔒</span><b>Private</b><br><small>Nothing is stored</small></div>
      </div>
    </div>""", unsafe_allow_html=True)
    consent = st.checkbox("I understand AceASD is a **screening aid, not a medical diagnosis**.")
    st.button("Let's begin →", type="primary", use_container_width=True,
              disabled=not consent, on_click=go, args=(STEP_PROFILE,))


def page_profile() -> None:
    st.markdown('<div class="card"><div class="q-illus" style="margin-bottom:10px">🧒</div>'
                '<h2 style="margin:0">Tell us about your child</h2>'
                '<p class="muted">These details help the model. They are only used for this screening.</p></div>',
                unsafe_allow_html=True)
    st.text_input("Child's first name or nickname (optional)", max_chars=30,
                  placeholder="e.g. Adam", **bind("name"))
    st.slider("Age (months)", 12, 36, **bind("age"))
    m = st.session_state.p_age
    st.caption(f"🎂 {m} months = {m // 12} year{'s' if m >= 24 else ''}"
               f"{f' {m % 12} month' + ('s' if m % 12 > 1 else '') if m % 12 else ''}")
    st.radio("Sex", ["Boy", "Girl"], horizontal=True, **bind("sex"))
    st.radio("Was your child born with jaundice?", ["No", "Yes"], horizontal=True, **bind("jaundice"))
    st.radio("Does a parent or sibling have an autism diagnosis?", ["No", "Yes"], horizontal=True,
             **bind("family"))
    c1, c2 = st.columns([1, 3])
    c1.button("← Back", use_container_width=True, on_click=go, args=(STEP_WELCOME,))
    c2.button("Start the questions →", type="primary", use_container_width=True,
              on_click=go, args=(STEP_PROFILE + 1,))


def page_question(i: int) -> None:
    q = QUESTIONS[i]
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
        for idx, opt in enumerate(q.options):
            mark = "✅" if current == idx else f"{idx + 1}."
            st.button(f"{mark}  {opt}", key=f"{q.key}_{idx}", use_container_width=True,
                      type="primary" if current == idx else "secondary",
                      on_click=answer, args=(q.key, idx, i))

    c1, c2 = st.columns(2)
    c1.button("← Back", key=f"back_{q.key}", use_container_width=True,
              on_click=go, args=(st.session_state.step - 1,))
    if current is not None:
        c2.button("Next →", key=f"next_{q.key}", use_container_width=True,
                  on_click=go, args=(st.session_state.step + 1,))


def page_review() -> None:
    st.markdown('<div class="card"><div class="q-illus" style="margin-bottom:10px">📋</div>'
                '<h2 style="margin:0">Check your answers</h2>'
                '<p class="muted">Tap any answer to change it.</p></div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(QUESTIONS):
        a = st.session_state.answers.get(q.key)
        label = f"{ICONS[q.key]}  Q{i + 1} · {q.hint}\n\n**{q.options[a] if a is not None else '⚠️ Not answered'}**"
        cols[i % 2].button(label, key=f"rev_{q.key}", use_container_width=True,
                           on_click=edit_question, args=(i,))

    missing = [q.key for q in QUESTIONS if q.key not in st.session_state.answers]
    if missing:
        st.warning(f"Please answer question {missing[0][1:]} before analysing.")
    if st.button("🔍 Analyse with AceASD", type="primary", use_container_width=True,
                 disabled=bool(missing)):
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
    else:
        title = "No significant autism traits detected"
        body = (f"{whose} answers do not show the pattern usually linked to autism right now. Keep watching "
                "their development and screen again in a few months. Trust your instincts: if you're "
                "worried, talk to a professional.")
        if r.qchat_flag:
            body += ("<br><br><b>Please note:</b> the Q-CHAT-10 score is above the referral cut-off, so "
                     "this result is borderline. We still recommend discussing it with your doctor.")

    st.markdown(f"""
    <div class="card" style="border-top:6px solid {color}">
      <div style="display:flex; gap:26px; align-items:center; flex-wrap:wrap">
        <div class="gauge">
          <svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="52" stroke="var(--line)"/>
            <circle class="fg" cx="60" cy="60" r="52" pathLength="100" stroke="{color}"
                    style="stroke-dasharray:{pct} 100"/></svg>
          <div class="g-center"><span class="g-num" style="color:{color}">{pct}%</span>
            <small>likelihood of<br>ASD traits</small></div>
        </div>
        <div style="flex:1; min-width:240px">
          <span class="badge" style="color:{color}; background:color-mix(in srgb, {color} 15%, transparent)">
            {r.risk_level} likelihood</span>
          <h2 style="margin:.4rem 0">{title}</h2>
          <p>{body}</p>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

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
    c2.markdown(f"""<div class="card"><h3 style="margin-top:0">🌳 What influenced the result</h3>
        <small class="muted">Flagged areas, ranked by how much the model relies on them.</small>
        {factors}</div>""", unsafe_allow_html=True)

    if r.asd_traits or r.qchat_flag:
        steps = [("Book a check-up", "See your paediatrician or family doctor and show them this result."),
                 ("Ask for a referral", "Request an assessment by a developmental specialist or a multidisciplinary team."),
                 ("Start supporting now", "You don't need a diagnosis to begin play-based activities, talking and shared reading.")]
    else:
        steps = [("Keep up routine check-ups", "Developmental reviews help spot changes early."),
                 ("Screen again later", "Repeat AceASD every few months until age 3, or sooner if something changes.")]
    steps.append(("Keep notes", "Write down examples of behaviours you notice, to share with professionals."))
    items = "".join(f"<li><b>{t}</b><span>{d}</span></li>" for t, d in steps)
    st.markdown(f'<div class="card"><h3 style="margin-top:0">🧭 Suggested next steps</h3>'
                f'<ol class="timeline">{items}</ol></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.button("↺ Start a new screening", type="primary", use_container_width=True, on_click=reset)
    safe_name = "".join(ch for ch in st.session_state.p_name if ch.isalnum()) or "child"
    c2.download_button("📄 Download PDF report", result_pdf(r),
                       file_name=f"AceASD_report_{safe_name}.pdf", mime="application/pdf",
                       use_container_width=True)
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
        header()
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
