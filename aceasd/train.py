"""Train and compare ML classifiers for AceASD, then save the selected one.

The setup mirrors the Altair AI Studio experiment in the project report:
  * Random Forest, SVM and k-NN with the same settings as in AI Studio
  * SVM and k-NN use Z-transformation (StandardScaler) fitted on training folds only
  * Main evaluation: 10-fold stratified cross-validation (local random seed 1992)
  * Supporting evaluation: a stratified 70/30 train/test split with the same seed
  * Baseline: the Q-CHAT-10 cut-off rule (score > 3)
The selected model (SVM by default) is then refitted on all data and saved.

Usage:
    python -m aceasd.train [--data path/to/toddler.csv] [--model SVM|"Random Forest"|k-NN|best]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import FEATURES, TARGET, load_dataset
from .questions import QUESTION_KEYS, REFERRAL_THRESHOLD

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "aceasd_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

SEED = 1992          # same local random seed as in AI Studio
CV_FOLDS = 10        # 10-fold stratified cross-validation
TEST_SIZE = 0.30     # supporting 70/30 split
DEFAULT_MODEL = "SVM"


def candidate_models(seed: int = SEED) -> dict:
    """The three models compared in the report, with the tuned AI Studio settings."""
    return {
        # Tuned in AI Studio (grid search, 10-fold CV on the 70% training set):
        # 100 trees, maximal depth 10, criterion gini_index.
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, criterion="gini", random_state=seed),
        # Tuned in AI Studio: Normalize (Z-transformation) + SVM, radial kernel,
        # C = 100, gamma = 0.01 (best of C 0.1/1/10/100 x gamma 0.01/0.1/1).
        # The calibration wrapper only turns the SVM's output into a probability
        # (for the likelihood gauge); the decision boundary is the same SVM.
        "SVM": make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(
                SVC(kernel="rbf", gamma=0.01, C=100.0, random_state=seed), ensemble=False)),
        # Tuned in AI Studio: Normalize (Z-transformation) + k-NN, k = 11, Euclidean distance.
        "k-NN": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=11, metric="euclidean")),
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


_CV_SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
               "f1": "f1", "roc_auc": "roc_auc"}


def _feature_importances(model, X, y, seed: int) -> dict:
    """Random Forest: built-in importances. SVM / k-NN: permutation importance
    (how much accuracy drops when one input is shuffled). Normalised to sum to 1."""
    raw = getattr(model, "feature_importances_", None)
    if raw is None:
        raw = permutation_importance(model, X, y, n_repeats=10, random_state=seed,
                                     scoring="accuracy").importances_mean
    raw = np.clip(np.asarray(raw, dtype=float), 0, None)
    total = raw.sum() or 1.0
    return {f: round(float(v / total), 4) for f, v in zip(FEATURES, raw)}


def train(data_path: str | None = None, seed: int = SEED, verbose: bool = True,
          model_name: str = DEFAULT_MODEL) -> dict:
    """Evaluate all candidate models, then deploy ``model_name`` (SVM by default).
    Pass ``model_name="best"`` to deploy the model with the highest 10-fold CV accuracy."""
    df, source = load_dataset(data_path)
    X, y = df[FEATURES], df[TARGET]

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)

    results = {}
    for name, model in candidate_models(seed).items():
        # Main result: 10-fold stratified cross-validation on all records.
        scores = cross_validate(model, X, y, cv=cv, scoring=_CV_SCORING)
        cv_pred = cross_val_predict(model, X, y, cv=cv)
        cv_summary = {k: {"mean": round(float(scores[f"test_{k}"].mean()), 4),
                          "std": round(float(scores[f"test_{k}"].std()), 4)}
                      for k in _CV_SCORING}
        tn, fp, fn, tp = confusion_matrix(y, cv_pred, labels=[0, 1]).ravel()
        cv_summary["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

        # Supporting result: 70/30 hold-out split.
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "cv": cv_summary,
            "cv_f1_mean": cv_summary["f1"]["mean"],
            "cv_f1_std": cv_summary["f1"]["std"],
            "test": _metrics(y_test, (prob >= 0.5).astype(int), prob),
        }
        if verbose:
            c, t = cv_summary, results[name]["test"]
            print(f"{name:14s} 10-fold CV: acc={c['accuracy']['mean']:.4f}±{c['accuracy']['std']:.4f} "
                  f"prec={c['precision']['mean']:.4f} rec={c['recall']['mean']:.4f} "
                  f"f1={c['f1']['mean']:.4f} auc={c['roc_auc']['mean']:.4f} | "
                  f"70/30: acc={t['accuracy']:.4f} rec={t['recall_sensitivity']:.4f}")

    # Baseline: the published Q-CHAT-10 cut-off rule (score > 3), on all records.
    rule_score = X[QUESTION_KEYS].sum(axis=1)
    baseline = _metrics(y, (rule_score > REFERRAL_THRESHOLD).astype(int),
                        rule_score / len(QUESTION_KEYS))
    if verbose:
        print(f"{'Q-CHAT rule >3':14s} acc={baseline['accuracy']:.4f} "
              f"rec={baseline['recall_sensitivity']:.4f} spec={baseline['specificity']:.4f}")

    if model_name == "best":
        best_name = max(results, key=lambda n: results[n]["cv"]["accuracy"]["mean"])
    elif model_name in results:
        best_name = model_name
    else:
        raise ValueError(f"Unknown model {model_name!r}; choose from {list(results)} or 'best'")

    # Refit the selected model on all data for deployment.
    best_model = candidate_models(seed)[best_name].fit(X, y)
    importances = _feature_importances(best_model, X, y, seed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": FEATURES, "name": best_name,
                 "importances": importances}, MODEL_PATH)

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source,
        "n_samples": int(len(df)),
        "asd_rate": round(float(np.mean(y)), 4),
        "evaluation": f"{CV_FOLDS}-fold stratified cross-validation (seed {seed}); "
                      f"supporting {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} split",
        "selected_model": best_name,
        "importance_method": ("Random Forest feature importance" if best_name == "Random Forest"
                              else "permutation importance"),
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
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Model to deploy (default: {DEFAULT_MODEL}; 'best' = highest CV accuracy)")
    args = parser.parse_args()
    train(args.data, args.seed, model_name=args.model)


if __name__ == "__main__":
    main()
