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
  (flagged areas ranked by Random Forest feature importance), next steps, and Print / save as PDF.
- Works on phones, supports dark mode, and respects the "reduce motion" setting.

## How it works

1. The parent answers the 10 Q-CHAT-10 questions (5 answer options each) and gives four
   background details: age in months, sex, jaundice at birth, and family history of ASD.
2. Each answer is turned into a 0/1 item score using the official Q-CHAT-10 rules.
   For A1–A9, the last three options score 1. A10 ("stares at nothing") is reverse-scored.
3. The 14 features go to the trained **Random Forest** (300 trees), which returns:
   - **ASD traits detected / not detected** (probability ≥ 0.5)
   - the model's probability and a **risk level** (Low < 40% ≤ Medium < 70% ≤ High)
   - the classic **Q-CHAT-10 score** (0–10) and whether it is above the referral cut-off (> 3)
   - the behaviour areas that were flagged, plus next steps

## Two ways to run it

AceASD comes with **two front-ends** that share the same questions, scoring and Random Forest
model (the `aceasd/` package), so they give identical results:

| | Command | Best for |
|---|---|---|
| **Streamlit** (`streamlit_app.py`) | `streamlit run streamlit_app.py` | Free public hosting on Streamlit Community Cloud; pure Python |
| **Flask** (`app.py`) | `python app.py` | Fully custom animated design, JSON API |

### Streamlit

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

The deployed model is a **Random Forest** (300 trees, `min_samples_leaf=2`). For comparison,
`aceasd/train.py` also evaluates Logistic Regression, Gradient Boosting, SVM (RBF) and
K-Nearest Neighbours on the same stratified 80/20 split with 5-fold cross-validation. The
Random Forest is then retrained on all the data and saved, together with its feature
importances, to `models/aceasd_model.joblib`. To deploy a different model, use
`python -m aceasd.train --model "Logistic Regression"`, or `--model best` to pick the highest CV F1. Accuracy, sensitivity, specificity and ROC-AUC for every model,
plus the plain Q-CHAT-10 cut-off rule as a baseline, are written to `models/metrics.json`
and shown on the **About & model** page.

### Training data — please read

The model in this repo was trained on a **synthetic dataset**
(`aceasd/data.py::generate_synthetic`). It is there so the system runs end to end. It is
**not** clinical evidence. To train on real data, use the public *Autism Screening Data for
Toddlers* dataset (Thabtah, 2018, on Kaggle). It has columns `A1..A10, Age_Mons, Sex,
Jaundice, Family_mem_with_ASD, Class/ASD Traits`.

```bash
cp "Toddler Autism dataset July 2018.csv" data/toddler_asd.csv
python -m aceasd.train
```

Note: in that public dataset the label was produced from the Q-CHAT-10 score (> 3).
Models trained on it will reach close to 100% accuracy simply by learning that rule.
For a meaningful model, use data where the label comes from a clinical diagnosis.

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
templates/, static/   Web UI
tests/                Pytest suite
```

## Reference

Allison C, Auyeung B, Baron-Cohen S. *Toward brief "Red Flags" for autism screening: The
Short Autism Spectrum Quotient and the Short Quantitative Checklist in 1,000 cases and
3,000 controls.* J Am Acad Child Adolesc Psychiatry. 2012;51(2):202–212.
