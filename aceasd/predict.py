"""Inference for AceASD."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import warnings

import joblib
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from .questions import QUESTIONS, REFERRAL_THRESHOLD, qchat_total, score_answers
from .train import MODEL_PATH, train


@dataclass
class ScreeningResult:
    asd_traits: bool  # ML model's prediction
    probability: float  # model probability of ASD traits (0..1)
    qchat_score: int  # 0..10
    qchat_flag: bool  # score > 3
    risk_level: str  # "Low" | "High"
    model_name: str
    flagged_items: list[str] = field(default_factory=list)
    # Flagged behaviour areas with the model's feature importance (0..1, relative),
    # sorted most influential first: [{"key", "label", "weight"}].
    factors: list[dict] = field(default_factory=list)


@lru_cache(maxsize=1)
def load_model():
    """Load the saved model, (re)training it if it is missing or was saved by an
    incompatible scikit-learn version (e.g. on a fresh cloud host)."""
    if MODEL_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                return joblib.load(MODEL_PATH)
        except Exception:  # noqa: BLE001 - any load failure -> retrain
            pass
    train(verbose=False)
    return joblib.load(MODEL_PATH)


def _risk_level(prob: float) -> str:
    """Two levels only, using the same 0.5 cut-off as ``asd_traits`` so the risk
    level always agrees with the headline result."""
    return "High" if prob >= 0.5 else "Low"


def predict(answers: dict[str, int], age_months: int, sex_male: bool,
            jaundice: bool, family_asd: bool) -> ScreeningResult:
    """Screen one child.

    ``answers`` maps "A1".."A10" to the 0-based index of the chosen option
    (0 = first/leftmost option in the questionnaire).
    """
    if not 12 <= int(age_months) <= 36:
        raise ValueError("Q-CHAT-10 is designed for toddlers aged 12 to 36 months.")
    items = score_answers(answers)
    bundle = load_model()
    row = {**items, "Age_Mons": int(age_months), "Sex": int(bool(sex_male)),
           "Jaundice": int(bool(jaundice)), "Family_mem_with_ASD": int(bool(family_asd))}
    X = pd.DataFrame([row], columns=bundle["features"])
    prob = float(bundle["model"].predict_proba(X)[0, 1])
    total = qchat_total(items)
    imp = bundle.get("importances") or {}
    top = max((imp.get(q.key, 0) for q in QUESTIONS), default=0) or 1
    factors = sorted(
        ({"key": q.key, "label": q.hint, "weight": imp.get(q.key, 0) / top}
         for q in QUESTIONS if items[q.key] == 1),
        key=lambda f: f["weight"], reverse=True)
    return ScreeningResult(
        asd_traits=prob >= 0.5,
        probability=prob,
        qchat_score=total,
        qchat_flag=total > REFERRAL_THRESHOLD,
        risk_level=_risk_level(prob),
        model_name=bundle["name"],
        flagged_items=[q.hint for q in QUESTIONS if items[q.key] == 1],
        factors=factors,
    )
