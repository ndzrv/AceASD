import pytest

from aceasd.questions import QUESTIONS, qchat_total, score_answers
from aceasd.predict import predict
from app import app

TYPICAL = {q.key: (4 if q.reverse else 0) for q in QUESTIONS}  # no red flags
ATYPICAL = {q.key: (0 if q.reverse else 4) for q in QUESTIONS}  # all red flags


def test_scoring_rules():
    assert qchat_total(score_answers(TYPICAL)) == 0
    assert qchat_total(score_answers(ATYPICAL)) == 10
    a1 = QUESTIONS[0]
    assert [a1.score(i) for i in range(5)] == [0, 0, 1, 1, 1]
    a10 = QUESTIONS[9]
    assert [a10.score(i) for i in range(5)] == [1, 1, 1, 0, 0]


def test_missing_answer_raises():
    with pytest.raises(ValueError):
        score_answers({"A1": 0})


def test_predictions_are_sensible():
    low = predict(TYPICAL, 24, True, False, False)
    high = predict(ATYPICAL, 24, True, False, False)
    assert not low.asd_traits and low.risk_level == "Low"
    assert high.asd_traits and high.risk_level == "High"
    assert high.qchat_flag and high.qchat_score == 10
    assert high.model_name == "SVM"
    assert len(high.factors) == 10 and high.factors[0]["weight"] == 1.0


def test_model_agrees_with_cutoff_at_borderline():
    # Score 3 (not flagged) and score 4 (flagged) should match the Q-CHAT-10 rule.
    three = {f"A{i}": (4 if i <= 3 else 0) for i in range(1, 10)}
    three["A10"] = 4
    four = {**three, "A4": 4}
    assert not predict(three, 24, True, False, False).asd_traits
    assert predict(four, 24, True, False, False).asd_traits


def test_borderline_note(client, monkeypatch):
    # Safety net: if the model ever disagrees with an above-cut-off score, the page says so.
    import app as app_module
    real = app_module.predict

    def disagreeing(*args, **kwargs):
        r = real(*args, **kwargs)
        r.asd_traits, r.probability, r.risk_level = False, 0.2, "Low"
        return r

    monkeypatch.setattr(app_module, "predict", disagreeing)
    data = {**{k: str(v) for k, v in ATYPICAL.items()}, "age_months": "24", "sex": "m"}
    resp = client.post("/screen", data=data)
    assert b"this result is borderline" in resp.data


def test_age_out_of_range():
    with pytest.raises(ValueError):
        predict(TYPICAL, 60, True, False, False)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_pages(client):
    assert client.get("/").status_code == 200
    about = client.get("/about")
    assert about.status_code == 200 and b"pays most attention to" in about.data


def test_form_submission(client):
    data = {**{k: str(v) for k, v in ATYPICAL.items()}, "age_months": "20", "sex": "m",
            "child_name": "<b>Adam</b>"}
    resp = client.post("/screen", data=data)
    assert resp.status_code == 200
    assert b"Early signs of autism traits detected" in resp.data
    assert b"&lt;b&gt;Adam&lt;/b&gt;" in resp.data  # name is escaped


def test_form_validation(client):
    resp = client.post("/screen", data={"age_months": "20"})
    assert resp.status_code == 400
    assert b"Please answer question 1" in resp.data


def test_api(client):
    resp = client.post("/api/screen", json={**TYPICAL, "age_months": 30, "sex": "f"})
    body = resp.get_json()
    assert resp.status_code == 200
    assert body["asd_traits_detected"] is False
    assert "disclaimer" in body


def test_pdf_report():
    from aceasd.report import build_pdf
    r = predict(ATYPICAL, 24, True, False, False)
    pdf = build_pdf(r, ATYPICAL, child_name="Ünal <b>", age_months=24, sex="Boy",
                    jaundice="No", family_asd="Yes")
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000


def test_only_two_risk_levels_matching_result():
    """Risk level is Low or High only, and always agrees with the headline result."""
    import itertools
    from aceasd.questions import QUESTIONS
    seen = set()
    # A spread of answer patterns from 0 to 10 flagged items.
    for flags in range(11):
        answers = {}
        for i, q in enumerate(QUESTIONS):
            flag = i < flags
            answers[q.key] = (0 if flag else 4) if q.reverse else (4 if flag else 0)
        for age, male, jaund, fam in itertools.product([14, 30], [True, False], [False, True], [False, True]):
            r = predict(answers, age, male, jaund, fam)
            seen.add(r.risk_level)
            assert r.risk_level in {"Low", "High"}
            assert (r.risk_level == "High") == r.asd_traits
    assert seen == {"Low", "High"}
