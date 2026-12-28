# AceASD — Autism Spectrum Disorder Early Detection

AceASD is a web app that parents can use at home to screen toddlers (12–36 months) for
early signs of autism spectrum disorder (ASD). It uses the **Q-CHAT-10** questionnaire
and a **machine-learning classifier**.

> ⚠️ **AceASD is a screening aid, not a diagnostic tool.** It does not replace formal
> diagnosis or assessment by medical professionals. A positive result means "talk to a
> professional", not "your child has autism".

## The experience

- **Welcome screen**: an animated intro, and the parent ticks a box to confirm they understand this is not a diagnosis.
- **Child profile**: an optional nickname (the questions then use it, e.g. "Does Adam point…"),
  an age slider, and tap-cards for sex, jaundice and family history.
- **One question per screen**: an illustration, a "💡 What should I look for?" tip, large
  tappable answer cards, auto-advance, a progress bar and dots, and keyboard shortcuts
  (<kbd>1</kbd>–<kbd>5</kbd> to answer, <kbd>←</kbd>/<kbd>→</kbd> to move).
- **Review screen**: all answers as cards; tap one to change it.
- **"Analysing" animation**, then an **animated result page** with a likelihood gauge,
  the Q-CHAT-10 score bar with the cut-off marker, "what influenced the result"
  (flagged areas ranked by the model's permutation importance), next steps, and Print / save as PDF.
- Works on phones, supports dark mode, and respects the "reduce motion" setting.

## How it works

1. The parent answers the 10 Q-CHAT-10 questions (5 answer options each) and gives four
   background details: age in months, sex, jaundice at birth, and family history of ASD.
2. Each answer is turned into a 0/1 item score using the official Q-CHAT-10 rules.
   For A1–A9, the last three options score 1. A10 ("stares at nothing") is reverse-scored.
3. The 14 features are scaled and go to the trained **Support Vector Machine (SVM)**, which returns:
   - **ASD traits detected / not detected** (probability ≥ 0.5)
   - the model's probability and a **risk level** (Low below 50%, High at 50% or above, matching the result)
   - the classic **Q-CHAT-10 score** (0–10) and whether it is above the referral cut-off (> 3)
   - the behaviour areas that were flagged, plus next steps

## Two ways to run it

AceASD comes with **two front-ends** that share the same questions, scoring and SVM
model (the `aceasd/` package), so they give identical results:

| | Command | Best for |
|---|---|---|
| **Streamlit** (`streamlit_app.py`) | `streamlit run streamlit_app.py` | Free public hosting on Streamlit Community Cloud; pure Python |
| **Flask** (`app.py`) | `python app.py` | Fully custom animated design, JSON API |

### Streamlit

The Streamlit app has a wide, two-column layout:
- **Ace the owl** guides parents with tips and encouragement.
- A **clickable journey map** shows the 10 questions.
- **Emoji answer tiles** make each choice quick to tap.
- A **live child card** fills in as the profile is completed.
- The result page has a **likelihood gauge**, a flip-card **behaviour map**, tabs for the score,
  next steps and answers, and a **PDF report**.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py      # opens http://localhost:8501
```

On Windows, if `pip` or `streamlit` is not recognised, use `py -m pip install -r requirements.txt`
and `py -m streamlit run streamlit_app.py`.

**Free public link:** push the repo to GitHub, go to <https://share.streamlit.io>, click
**Create app**, pick this repository, branch `main`, main file `streamlit_app.py`, then **Deploy**.
You get a link like `https://aceasd.streamlit.app` that works on any phone.

## Quick start (Flask)

```bash
pip install -r requirements.txt
python -m aceasd.train      # train and compare models, save the best one
python app.py               # open http://127.0.0.1:5000
python -m pytest -q         # run the tests
```

A trained model is already in `models/`, so `python app.py` works straight away.

## Machine learning

The training setup mirrors the Altair AI Studio experiment in the project report. The
hyperparameters were tuned in AI Studio with a grid search (10-fold stratified cross-validation
on the 70% training set) and are re-implemented here:

| Model | Tuned settings |
|---|---|
| Random Forest | 100 trees, maximal depth 10, gini index |
| **SVM (deployed)** | Z-transformation scaling, RBF (radial) kernel, **C = 100, gamma = 0.01** |
| k-NN | Z-transformation scaling, k = 11, Euclidean distance |

All three are evaluated with **10-fold stratified cross-validation** (seed 1992) and a stratified
70/30 split, and compared with the Q-CHAT-10 cut-off rule. The tuned SVM had the best results
(100% accuracy, precision, recall, F1 and AUC in both AI Studio and Python), so it is refitted on
all 1,054 records and saved to `models/aceasd_model.joblib`. Results are written to
`models/metrics.json` and shown on the **About & model** page.

```bash
python -m aceasd.train                          # retrain and deploy SVM
python -m aceasd.train --model "Random Forest"  # deploy a different model
```

### Training data

The model is trained on the public *Autism Screening Data for Toddlers* dataset (Thabtah,
2018, Kaggle), stored at `data/toddler_asd.csv` (1,054 records). Note: in this dataset the
label was produced from the Q-CHAT-10 score (> 3), so the rule itself scores 100% and the
models learn that screening rule from the data. If the CSV is missing, a synthetic
demonstration dataset is generated instead (`aceasd/data.py::generate_synthetic`).

## JSON API

`POST /api/screen` with the answer index (0–4) for each question:

```json
{"A1": 0, "A2": 1, "A3": 3, "A4": 4, "A5": 2, "A6": 3, "A7": 1, "A8": 2, "A9": 3, "A10": 4,
 "age_months": 24, "sex": "m", "jaundice": false, "family_asd": false}
```

## Project layout

```
streamlit_app.py      Streamlit web app
.streamlit/config.toml  Streamlit theme
app.py                Flask web app + JSON API
aceasd/questions.py   Q-CHAT-10 questions, options and scoring rules
aceasd/data.py        Real-dataset loader and synthetic data generator
aceasd/train.py       Model comparison, selection and saving
aceasd/predict.py     Inference used by the app
aceasd/report.py      PDF screening report (Streamlit "Download PDF report" button)
templates/, static/   Web UI
tests/                Pytest suite
```

## Reference

Allison C, Auyeung B, Baron-Cohen S. *Toward brief "Red Flags" for autism screening: The
Short Autism Spectrum Quotient and the Short Quantitative Checklist in 1,000 cases and
3,000 controls.* J Am Acad Child Adolesc Psychiatry. 2012;51(2):202–212.
