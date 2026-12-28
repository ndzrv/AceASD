"""PDF screening report for AceASD.

``build_pdf(...)`` returns the bytes of a one-to-two page A4 report that parents
can save, print or show to a doctor. Used by the Streamlit app's download button.
"""

from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from .predict import ScreeningResult
from .questions import QUESTIONS, score_answers

BRAND = colors.HexColor("#6d4aff")
BRAND_SOFT = colors.HexColor("#efeaff")
INK = colors.HexColor("#1e1b3a")
MUTED = colors.HexColor("#6b6889")
LINE = colors.HexColor("#e7e3f7")
RISK_COLOURS = {"Low": colors.HexColor("#16a37f"), "Medium": colors.HexColor("#f29a1f"),
                "High": colors.HexColor("#e5484d")}

DISCLAIMER = ("AceASD is a screening aid, not a diagnosis. It does not replace assessment by a "
              "paediatrician, developmental specialist or other qualified medical professional. "
              "If you are worried about your child's development, please talk to a healthcare "
              "professional.")


def _latin1(text: str) -> str:
    """The built-in PDF fonts only cover Latin-1, so replace anything else."""
    text = (text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
            .replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"'))
    return text.encode("latin-1", "replace").decode("latin-1")


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_latin1(text), style)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()["Normal"]
    mk = lambda name, **kw: ParagraphStyle(name, parent=base, **{"textColor": INK, **kw})  # noqa: E731
    return {
        "body": mk("body", fontSize=10, leading=14),
        "small": mk("small", fontSize=8.5, leading=11.5, textColor=MUTED),
        "h2": mk("h2", fontName="Helvetica-Bold", fontSize=13, leading=17, spaceBefore=10, spaceAfter=6),
        "headline": mk("headline", fontName="Helvetica-Bold", fontSize=16, leading=20),
        "cell": mk("cell", fontSize=9, leading=12),
        "cellb": mk("cellb", fontName="Helvetica-Bold", fontSize=9, leading=12),
        "big": mk("big", fontName="Helvetica-Bold", fontSize=22, leading=26, alignment=TA_CENTER),
        "label": mk("label", fontSize=8, leading=10, textColor=MUTED, alignment=TA_CENTER),
    }


def _score_bar(score: int, colour, width: float = 170 * mm) -> Drawing:
    """Ten boxes, the first ``score`` filled, with a marker at the >3 cut-off."""
    gap, h = 4, 14
    box = (width - 9 * gap) / 10
    d = Drawing(width, h + 16)
    d.hAlign = "LEFT"
    for i in range(10):
        d.add(Rect(i * (box + gap), 12, box, h, rx=3, ry=3, strokeColor=None,
                   fillColor=colour if i < score else LINE))
    x = 3 * (box + gap) - gap / 2
    d.add(Line(x, 8, x, h + 16, strokeColor=INK, strokeWidth=1.5))
    d.add(String(x + 3, 0, "referral cut-off (score above 3)", fontName="Helvetica",
                 fontSize=7, fillColor=MUTED))
    return d


def _weight_bar(weight: float, width: float = 60 * mm) -> Drawing:
    d = Drawing(width, 8)
    d.add(Rect(0, 0, width, 7, rx=3.5, ry=3.5, strokeColor=None, fillColor=LINE))
    d.add(Rect(0, 0, max(width * weight, 4), 7, rx=3.5, ry=3.5, strokeColor=None, fillColor=BRAND))
    return d


def build_pdf(result: ScreeningResult, answers: dict[str, int], *, child_name: str = "",
              age_months: int, sex: str, jaundice: str, family_asd: str,
              when: datetime | None = None) -> bytes:
    """Render the screening report and return the PDF bytes."""
    when = when or datetime.now()
    s = _styles()
    risk_colour = RISK_COLOURS.get(result.risk_level, BRAND)
    name = child_name.strip()
    whose = f"{escape(name)}'s" if name else "Your child's"
    items = score_answers(answers)
    page_w = A4[0] - 40 * mm

    def on_page(canvas, doc):
        canvas.saveState()
        # Header band
        canvas.setFillColor(BRAND)
        canvas.rect(0, A4[1] - 28 * mm, A4[0], 28 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.roundRect(20 * mm, A4[1] - 20 * mm, 11 * mm, 11 * mm, 2.5 * mm, stroke=0, fill=1)
        canvas.setFillColor(BRAND)
        canvas.setFont("Helvetica-Bold", 15)
        canvas.drawCentredString(25.5 * mm, A4[1] - 16.8 * mm, "A")
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 18)
        canvas.drawString(35 * mm, A4[1] - 15 * mm, "AceASD")
        canvas.setFont("Helvetica", 10)
        canvas.drawString(35 * mm, A4[1] - 20.5 * mm, "Early ASD screening summary (Q-CHAT-10)")
        canvas.drawRightString(A4[0] - 20 * mm, A4[1] - 15 * mm, when.strftime("%d %B %Y, %H:%M"))
        # Footer
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(20 * mm, 10 * mm, "AceASD is a screening aid, not a medical diagnosis.")
        canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    story = []

    # --- Child details
    details = [
        [_p("<b>Child</b>", s["cell"]), _p(escape(name) or "-", s["cell"]),
         _p("<b>Age</b>", s["cell"]), _p(f"{age_months} months", s["cell"])],
        [_p("<b>Sex</b>", s["cell"]), _p(sex, s["cell"]),
         _p("<b>Jaundice at birth</b>", s["cell"]), _p(jaundice, s["cell"])],
        [_p("<b>Family history of ASD</b>", s["cell"]), _p(family_asd, s["cell"]), "", ""],
    ]
    t = Table(details, colWidths=[38 * mm, 47 * mm, 38 * mm, 47 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BRAND_SOFT),
                           ("ROUNDEDCORNERS", [6, 6, 6, 6]),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    story += [t, Spacer(1, 10)]

    # --- Result box
    if result.asd_traits:
        headline = "Early signs of autism traits detected"
        text = (f"{whose} answers show a pattern often seen in children with autism. <b>This is not "
                "a diagnosis.</b> Many children with these signs do not have autism, but a "
                "developmental assessment is recommended so you can get clear answers and early "
                "support if needed.")
    else:
        headline = "No significant autism traits detected"
        text = (f"{whose} answers do not show the pattern usually linked to autism right now. Keep "
                "watching their development and screen again in a few months. Trust your instincts: "
                "if you are worried, talk to a professional.")
        if result.qchat_flag:
            text += ("<br/><br/><b>Please note:</b> the Q-CHAT-10 score is above the referral cut-off, "
                     "so this result is borderline. We still recommend discussing it with your doctor.")
    pct = round(result.probability * 100)
    big = ParagraphStyle("bigc", parent=s["big"], textColor=risk_colour)
    stats = Table([[_p(f"{pct}%", big), _p(f"{result.qchat_score}/10", s["big"]),
                    _p(result.risk_level, big)],
                   [_p(f"{result.model_name} likelihood", s["label"]),
                    _p("Q-CHAT-10 score", s["label"]), _p("Risk level", s["label"])]],
                  colWidths=[(page_w - 16) / 3] * 3)
    stats.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.white),
                               ("ROUNDEDCORNERS", [6, 6, 6, 6]),
                               ("LINEAFTER", (0, 0), (1, -1), 0.5, LINE),
                               ("TOPPADDING", (0, 0), (-1, 0), 8), ("BOTTOMPADDING", (0, -1), (-1, -1), 8)]))
    box = Table([[_p(headline, ParagraphStyle("hl", parent=s["headline"], textColor=risk_colour))],
                 [_p(text, s["body"])], [stats]], colWidths=[page_w])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#faf9ff")),
                             ("BOX", (0, 0), (-1, -1), 1, LINE),
                             ("LINEABOVE", (0, 0), (-1, 0), 4, risk_colour),
                             ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, -1), (-1, -1), 8)]))
    story += [KeepTogether([_p("Result", s["h2"]), box]), Spacer(1, 4)]

    # --- Q-CHAT-10 score bar
    story += [KeepTogether([
        _p("Q-CHAT-10 score", s["h2"]),
        _p(f"<b>{result.qchat_score} of 10</b> items flagged - "
           f"{'above' if result.qchat_flag else 'not above'} the standard referral cut-off.", s["body"]),
        Spacer(1, 4), _score_bar(result.qchat_score, risk_colour, page_w - 12)])]

    # --- Influencing factors
    if result.factors:
        rows = [[_p(f["label"], s["cellb"]), _weight_bar(f["weight"])] for f in result.factors]
        ft = Table(rows, colWidths=[70 * mm, 64 * mm], hAlign="LEFT")
        ft.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        story += [KeepTogether([_p("Areas to discuss with a professional", s["h2"]),
                                _p("Behaviour areas where the answers raised a flag, ranked by how much "
                                   "the model relies on them.", s["small"]), Spacer(1, 4), ft])]
    else:
        story += [_p("Areas to discuss with a professional", s["h2"]),
                  _p("No behaviour areas were flagged in this screening.", s["body"])]

    # --- Answers table
    rows = [[_p("<b>#</b>", s["cell"]), _p("<b>Question</b>", s["cell"]),
             _p("<b>Answer</b>", s["cell"]), _p("<b>Flag</b>", s["cell"])]]
    flagged_rows = []
    for i, q in enumerate(QUESTIONS):
        flagged = items[q.key] == 1
        rows.append([_p(str(i + 1), s["cell"]), _p(escape(q.text), s["cell"]),
                     _p(escape(q.options[answers[q.key]]), s["cellb"]),
                     _p("Yes" if flagged else "-", s["cellb"] if flagged else s["cell"])])
        if flagged:
            flagged_rows.append(i + 1)
    at = Table(rows, colWidths=[8 * mm, 105 * mm, 42 * mm, 15 * mm], repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), BRAND_SOFT),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    style += [("TEXTCOLOR", (3, r), (3, r), risk_colour) for r in flagged_rows]
    style += [("BACKGROUND", (3, r), (3, r), colors.HexColor("#fff4f4")) for r in flagged_rows]
    at.setStyle(TableStyle(style))
    story += [_p("Your answers", s["h2"]), at]

    # --- Next steps
    if result.asd_traits or result.qchat_flag:
        steps = [("Book a check-up", "See your paediatrician or family doctor and show them this report."),
                 ("Ask for a referral", "Request an assessment by a developmental specialist or a "
                  "multidisciplinary team."),
                 ("Start supporting now", "You don't need a diagnosis to begin play-based activities, "
                  "talking and shared reading.")]
    else:
        steps = [("Keep up routine check-ups", "Developmental reviews help spot changes early."),
                 ("Screen again later", "Repeat AceASD every few months until age 3, or sooner if "
                  "something changes.")]
    steps.append(("Keep notes", "Write down examples of behaviours you notice, to share with professionals."))
    st_rows = [[_p(f"<b>{n}</b>", ParagraphStyle("num", parent=s["body"], textColor=colors.white,
                                                   alignment=TA_CENTER)),
                _p(f"<b>{a}</b><br/>{b}", s["body"])] for n, (a, b) in enumerate(steps, 1)]
    stt = Table(st_rows, colWidths=[8 * mm, page_w - 8 * mm])
    stt.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), BRAND),
                             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                             ("LINEBELOW", (0, 0), (-1, -2), 4, colors.white),
                             ("LEFTPADDING", (1, 0), (1, -1), 8)]))
    story += [KeepTogether([_p("Suggested next steps", s["h2"]), stt])]

    # --- Disclaimer
    disc = Table([[_p(f"<b>Important.</b> {DISCLAIMER}", s["small"])]], colWidths=[page_w])
    disc.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff7e6")),
                              ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#ffd59a")),
                              ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [Spacer(1, 12), KeepTogether([disc])]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=36 * mm, bottomMargin=18 * mm,
                            title="AceASD screening summary", author="AceASD",
                            subject="Q-CHAT-10 early autism screening result")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return buf.getvalue()
