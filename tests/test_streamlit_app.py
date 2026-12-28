"""End-to-end test of the Streamlit app using Streamlit's AppTest harness."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def click(at, label_start: str):
    btn = next(b for b in at.button if b.label.startswith(label_start))
    btn.click()
    return at.run()


def test_full_screening_flow():
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.button[0].disabled  # "Let's begin" needs consent

    at.checkbox[0].check()
    at = click(at.run(), "Let's begin")
    at.text_input[0].input("Adam")
    at.slider[0].set_value(20)
    at = at.run()
    at = click(at, "Start the questions")
    assert "Adam" in "".join(m.value for m in at.markdown)  # questions are personalised

    # Answer all 10 questions with the most "atypical" option (index 4, or 0 for A10).
    for i in range(10):
        option = 0 if i == 9 else 4
        at.button(key=f"A{i + 1}_{option}").click()
        at = at.run()
    assert any("Check your answers" in m.value for m in at.markdown)

    at = click(at, "🔍 Analyse")
    assert not at.exception
    text = "".join(m.value for m in at.markdown)
    assert "Early signs of autism traits detected" in text
    assert "Adam&#x27;s" in text or "Adam's" in text  # profile survived across pages
    assert "10</span>" in text  # Q-CHAT-10 score of 10


def test_about_page():
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()
    at.session_state["nav"] = "🧩 About & model"
    at = at.run()
    assert not at.exception
    assert any("SVM" in m.value for m in at.markdown)


def test_result_has_pdf_download():
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()
    at.session_state["answers"] = {q: 0 for q in [f"A{i}" for i in range(1, 11)]}
    at.session_state["step"] = 1
    at.run()
    from aceasd.predict import predict
    at.session_state["result"] = predict(at.session_state["answers"], 24, True, False, False)
    at.session_state["step"] = 13
    at = at.run()
    assert not at.exception
    assert any("PDF" in getattr(el, "label", "") for el in at.get("download_button"))

    # The "How accurate" button on the result page opens About & model, and the
    # back button returns to the same result.
    at = click(at, "📊 How accurate")
    assert any("About AceASD" in t.value for t in at.title)
    at = click(at, "← Back to your result")
    assert not at.title and any("Download PDF" in el.label for el in at.get("download_button"))
