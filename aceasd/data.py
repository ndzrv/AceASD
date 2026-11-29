"""Dataset loading / generation for AceASD.

The model is trained on the column layout of the public "Autism Screening Data
for Toddlers" dataset (Thabtah, 2018), which is built on Q-CHAT-10:

    A1..A10, Age_Mons, Sex, Jaundice, Family_mem_with_ASD, Class/ASD Traits

If you place that CSV at ``data/toddler_asd.csv`` (or pass ``--data``), it is
used for training. Otherwise a *synthetic* dataset with the same schema is
generated so the system works out of the box. Synthetic data is for
demonstration only; retrain on real, clinically validated data before any
real-world use.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .questions import QUESTION_KEYS

FEATURES = QUESTION_KEYS + ["Age_Mons", "Sex", "Jaundice", "Family_mem_with_ASD"]
TARGET = "ASD"

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "toddler_asd.csv"

# Probability that each item scores 1 (i.e. is a "red flag") for children
# without and with ASD. Social-communication items (name response, pointing,
# joint attention, gestures) are made most discriminative; staring (A10) and
# first words (A8) less so, which reflects their weaker reported loadings.
_P_FLAG_TD = np.array([0.10, 0.12, 0.10, 0.15, 0.15, 0.12, 0.20, 0.25, 0.08, 0.30])
_P_FLAG_ASD = np.array([0.75, 0.75, 0.70, 0.85, 0.70, 0.80, 0.60, 0.65, 0.65, 0.55])


def generate_synthetic(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic toddler screening dataset with a latent ASD label.

    The label is a latent "true" status, not the Q-CHAT cut-off, so the model
    has to learn which item combinations matter rather than re-derive the rule.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(12, 37, size=n)  # 12-36 months
    sex = rng.integers(0, 2, size=n)  # 1 = male
    jaundice = (rng.random(n) < 0.27).astype(int)
    family = (rng.random(n) < 0.16).astype(int)

    # Prior risk: higher for boys and for a family history of ASD.
    logit = -1.4 + 0.8 * sex + 1.0 * family + 0.15 * jaundice
    p_asd = 1.0 / (1.0 + np.exp(-logit))
    asd = (rng.random(n) < p_asd).astype(int)

    # Child-level severity varies, so ASD presentations are heterogeneous.
    severity = np.clip(rng.normal(1.0, 0.25, size=n), 0.4, 1.4)
    p_items = np.where(
        asd[:, None] == 1,
        np.clip(_P_FLAG_ASD[None, :] * severity[:, None], 0.02, 0.98),
        _P_FLAG_TD[None, :] * np.ones((n, 1)),
    )
    items = (rng.random((n, len(QUESTION_KEYS))) < p_items).astype(int)

    df = pd.DataFrame(items, columns=QUESTION_KEYS)
    df["Age_Mons"] = age
    df["Sex"] = sex
    df["Jaundice"] = jaundice
    df["Family_mem_with_ASD"] = family
    df[TARGET] = asd
    return df


def _normalise_real(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the public toddler dataset's columns to AceASD's schema."""
    df = df.rename(columns=lambda c: c.strip())
    target_col = next(
        (c for c in df.columns if c.lower().replace(" ", "") in
         {"class/asdtraits", "asd", "class", "class/asd"}),
        None,
    )
    if target_col is None:
        raise ValueError("Could not find a target column (e.g. 'Class/ASD Traits').")

    def yes(series: pd.Series) -> pd.Series:
        return series.astype(str).str.strip().str.lower().isin({"yes", "1", "true", "m"}).astype(int)

    out = pd.DataFrame({k: df[k].astype(int) for k in QUESTION_KEYS})
    out["Age_Mons"] = df["Age_Mons"].astype(int)
    out["Sex"] = yes(df["Sex"])  # 'm' -> 1
    out["Jaundice"] = yes(df["Jaundice"])
    out["Family_mem_with_ASD"] = yes(df["Family_mem_with_ASD"])
    out[TARGET] = yes(df[target_col])
    return out


def load_dataset(path: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    """Return (dataframe, source_description)."""
    path = Path(path) if path else DEFAULT_DATA_PATH
    if path.exists():
        return _normalise_real(pd.read_csv(path)), f"real dataset: {path.name}"
    return generate_synthetic(), "synthetic dataset (no real CSV found)"
