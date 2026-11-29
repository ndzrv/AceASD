"""AceASD web application: Q-CHAT-10 home screening for parents.

Run:  python app.py   then open http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import os

from flask import Flask, jsonify, render_template, request

from aceasd.predict import predict
from aceasd.questions import ICONS, QUESTION_KEYS, QUESTIONS, TIPS
from aceasd.train import METRICS_PATH

app = Flask(__name__)


def _parse(form) -> dict:
    """Validate form/JSON input; raises ValueError with a parent-friendly message."""
    answers = {}
    for q in QUESTIONS:
        raw = form.get(q.key)
        if raw is None or str(raw).strip() == "":
            raise ValueError(f"Please answer question {q.key[1:]}.")
        try:
            idx = int(raw)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid answer for question {q.key[1:]}.") from None
        if not 0 <= idx < len(q.options):
            raise ValueError(f"Invalid answer for question {q.key[1:]}.")
        answers[q.key] = idx

    try:
        age = int(form.get("age_months", ""))
    except (TypeError, ValueError):
        raise ValueError("Please enter your child's age in months.") from None
    if not 12 <= age <= 36:
        raise ValueError("Q-CHAT-10 is designed for children aged 12 to 36 months.")

    def flag(name: str) -> bool:
        return str(form.get(name, "")).lower() in {"1", "yes", "true", "on", "m", "male"}

    return {"answers": answers, "age_months": age, "sex_male": flag("sex"),
            "jaundice": flag("jaundice"), "family_asd": flag("family_asd")}


@app.get("/")
def index():
    return render_template("index.html", questions=QUESTIONS, icons=ICONS, tips=TIPS,
                           error=None, form={})


@app.post("/screen")
def screen():
    try:
        args = _parse(request.form)
    except ValueError as exc:
        return render_template("index.html", questions=QUESTIONS, icons=ICONS, tips=TIPS,
                               error=str(exc), form=request.form), 400
    result = predict(**args)
    child_name = request.form.get("child_name", "").strip()[:30]
    return render_template("result.html", r=result, icons=ICONS, child_name=child_name)


@app.post("/api/screen")
def api_screen():
    """JSON API. Body: {"A1": 0..4, ..., "A10": 0..4, "age_months": 24,
    "sex": "m"|"f", "jaundice": bool, "family_asd": bool}"""
    payload = request.get_json(silent=True) or {}
    try:
        args = _parse(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    r = predict(**args)
    return jsonify({
        "asd_traits_detected": r.asd_traits,
        "probability": round(r.probability, 4),
        "risk_level": r.risk_level,
        "qchat10_score": r.qchat_score,
        "qchat10_referral_suggested": r.qchat_flag,
        "flagged_areas": r.flagged_items,
        "factors": r.factors,
        "model": r.model_name,
        "disclaimer": "AceASD is a screening aid only and does not provide a diagnosis. "
                      "Please consult a qualified healthcare professional.",
    })


@app.get("/about")
def about():
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
    labels = {q.key: f"{ICONS[q.key]} {q.hint}" for q in QUESTIONS}
    labels.update({"Age_Mons": "🎂 Age (months)", "Sex": "🚻 Sex",
                   "Jaundice": "🟡 Jaundice at birth", "Family_mem_with_ASD": "👪 Family history"})
    importances = sorted((metrics or {}).get("feature_importances", {}).items(),
                         key=lambda kv: kv[1], reverse=True)
    top = importances[0][1] if importances else 1
    return render_template("about.html", m=metrics, labels=labels,
                           importances=importances, top=top)


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1",
            port=int(os.environ.get("PORT", 5000)))
