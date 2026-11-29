"""Train and compare ML classifiers for AceASD, then save the best one.

Usage:
    python -m aceasd.train [--data path/to/toddler.csv]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import FEATURES, TARGET, load_dataset
from .questions import QUESTION_KEYS, REFERRAL_THRESHOLD

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "aceasd_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def candidate_models(seed: int = 42) -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), CalibratedClassifierCV(SVC(random_state=seed), ensemble=False)),
        "K-Nearest Neighbours": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    }


def _metrics(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall_sensitivity": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "specificity": round(tn / (tn + fp) if (tn + fp) else 0.0, 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4) if y_prob is not None else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


DEFAULT_MODEL = "Random Forest"


def train(data_path: str | None = None, seed: int = 42, verbose: bool = True,
          model_name: str = DEFAULT_MODEL) -> dict:
    """Evaluate all candidate models for comparison, then deploy ``model_name``
    (Random Forest by default). Pass ``model_name="best"`` to deploy whichever
    model has the highest cross-validated F1."""
    df, source = load_dataset(data_path)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = {}
    for name, model in candidate_models(seed).items():
        # Select on F1: balances catching ASD cases (recall) and false alarms.
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "cv_f1_std": round(float(cv_f1.std()), 4),
            "test": _metrics(y_test, (prob >= 0.5).astype(int), prob),
        }
        if verbose:
            t = results[name]["test"]
            print(f"{name:22s} CV-F1={cv_f1.mean():.3f}±{cv_f1.std():.3f}  "
                  f"test acc={t['accuracy']:.3f} sens={t['recall_sensitivity']:.3f} "
                  f"spec={t['specificity']:.3f} AUC={t['roc_auc']:.3f}")

    # Baseline: the published Q-CHAT-10 cut-off rule (score > 3).
    rule_score = X_test[QUESTION_KEYS].sum(axis=1)
    baseline = _metrics(y_test, (rule_score > REFERRAL_THRESHOLD).astype(int),
                        rule_score / len(QUESTION_KEYS))
    if verbose:
        print(f"{'Q-CHAT-10 rule (>3)':22s} test acc={baseline['accuracy']:.3f} "
              f"sens={baseline['recall_sensitivity']:.3f} spec={baseline['specificity']:.3f}")

    if model_name == "best":
        best_name = max(results, key=lambda n: results[n]["cv_f1_mean"])
    elif model_name in results:
        best_name = model_name
    else:
        raise ValueError(f"Unknown model {model_name!r}; choose from {list(results)} or 'best'")
    # Refit the selected model on all data for deployment.
    best_model = candidate_models(seed)[best_name].fit(X, y)
    importances = getattr(best_model, "feature_importances_", None)
    importances = ({f: round(float(v), 4) for f, v in zip(FEATURES, importances)}
                   if importances is not None else {})

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": FEATURES, "name": best_name,
                 "importances": importances}, MODEL_PATH)

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source,
        "n_samples": int(len(df)),
        "asd_rate": round(float(np.mean(y)), 4),
        "selected_model": best_name,
        "feature_importances": importances,
        "models": results,
        "qchat_rule_baseline": baseline,
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2))
    if verbose:
        print(f"\nData: {source} ({len(df)} rows)")
        print(f"Deployed model: {best_name} -> {MODEL_PATH}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AceASD screening model.")
    parser.add_argument("--data", help="CSV with A1..A10, Age_Mons, Sex, Jaundice, "
                        "Family_mem_with_ASD and Class/ASD Traits columns")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Model to deploy (default: {DEFAULT_MODEL}; 'best' = highest CV F1)")
    args = parser.parse_args()
    train(args.data, args.seed, model_name=args.model)


if __name__ == "__main__":
    main()
