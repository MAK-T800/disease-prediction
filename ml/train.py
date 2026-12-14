"""Train, compare, and export the calibrated multi-model ensemble for symptom-based disease prediction."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


def evaluate_model(
    model: Any,
    X: pd.DataFrame,
    y_true: np.ndarray,
    all_labels: np.ndarray,
    label_encoder: LabelEncoder,
    disease_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Compute top-1/3/5 accuracy, macro F1, log-loss, and per-category breakdown."""
    probs = model.predict_proba(X)
    y_pred = np.argmax(probs, axis=1)

    top1 = float(accuracy_score(y_true, y_pred))
    top3 = float(top_k_accuracy_score(y_true, probs, k=3, labels=all_labels))
    top5 = float(top_k_accuracy_score(y_true, probs, k=5, labels=all_labels))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    ll = float(log_loss(y_true, probs, labels=all_labels))

    # Per-category top-1 and top-3 accuracy
    disease_names_true = label_encoder.inverse_transform(y_true)
    top3_indices = np.argsort(probs, axis=1)[:, -3:]
    cat_stats: dict[str, dict[str, int]] = {}
    for i, d_name in enumerate(disease_names_true):
        cat = disease_metadata.get(d_name, {}).get("category", "Other")
        bucket = cat_stats.setdefault(cat, {"n": 0, "top1": 0, "top3": 0})
        bucket["n"] += 1
        if y_pred[i] == y_true[i]:
            bucket["top1"] += 1
        if y_true[i] in top3_indices[i]:
            bucket["top3"] += 1

    per_category = {
        cat: {
            "samples": vals["n"],
            "top1_accuracy": round(vals["top1"] / vals["n"], 4),
            "top3_accuracy": round(vals["top3"] / vals["n"], 4),
        }
        for cat, vals in sorted(cat_stats.items())
    }

    return {
        "top1_accuracy": round(top1, 4),
        "top3_accuracy": round(top3, 4),
        "top5_accuracy": round(top5, 4),
        "macro_f1": round(macro_f1, 4),
        "log_loss": round(ll, 4),
        "per_category": per_category,
    }


def compute_diagnostic_profiles(
    X_train: np.ndarray, y_train: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute P(symptom | disease) and TF-IDF-style diagnostic specificity weights per (disease, symptom)."""
    n_features = X_train.shape[1]
    prob_matrix = np.zeros((n_classes, n_features), dtype=np.float32)

    for c in range(n_classes):
        mask = y_train == c
        if mask.any():
            prob_matrix[c] = X_train[mask].mean(axis=0)

    # Diagnostic weight: P(s | d) * log((n_classes + 1) / (disease_freq(s) + 1))
    # Rewards symptoms that are both common in disease d AND specific (not present in every disease).
    disease_freq = (prob_matrix >= 0.15).sum(axis=0).astype(np.float32)
    idf = np.log((n_classes + 1.0) / (disease_freq + 1.0)) + 0.5
    diag_weight = prob_matrix * idf[None, :]
    return prob_matrix, diag_weight.astype(np.float32)


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    test_partial_df = pd.read_csv(PROCESSED_DIR / "test_partial.csv")

    with open(PROCESSED_DIR / "disease_metadata.json", "r", encoding="utf-8") as f:
        disease_metadata = json.load(f)

    feature_cols = [c for c in train_df.columns if c != "disease"]
    X_train = train_df[feature_cols].astype(np.float32)
    X_test = test_df[feature_cols].astype(np.float32)
    X_test_partial = test_partial_df[feature_cols].astype(np.float32)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["disease"].astype(str))
    y_test = le.transform(test_df["disease"].astype(str))
    y_test_partial = le.transform(test_partial_df["disease"].astype(str))
    all_labels = np.arange(len(le.classes_))

    print(f"Training models on {len(X_train):,} samples, {len(feature_cols)} features, {len(le.classes_)} diseases...")

    lr = LogisticRegression(C=1.5, max_iter=1000, random_state=42)
    rf = RandomForestClassifier(n_estimators=250, min_samples_leaf=2, n_jobs=-1, random_state=42)
    lgbm = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.06,
        num_leaves=31,
        subsample_for_bin=20000,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    models_to_compare: dict[str, Any] = {
        "LogisticRegression": lr,
        "RandomForest": rf,
        "LightGBM": lgbm,
    }

    comparison_full: dict[str, Any] = {}
    comparison_partial: dict[str, Any] = {}

    for name, clf in models_to_compare.items():
        print(f"  Fitting {name}...")
        clf.fit(X_train, y_train)
        comparison_full[name] = evaluate_model(clf, X_test, y_test, all_labels, le, disease_metadata)
        comparison_partial[name] = evaluate_model(clf, X_test_partial, y_test_partial, all_labels, le, disease_metadata)
        print(
            f"    {name:18s} | Full Top-1: {comparison_full[name]['top1_accuracy']:.4f} "
            f"Top-3: {comparison_full[name]['top3_accuracy']:.4f} | "
            f"Partial(2-3 sym) Top-3: {comparison_partial[name]['top3_accuracy']:.4f}"
        )

    # Fit Soft-Voting Ensemble (LR weight=2, RF weight=1, LGBM weight=2)
    print("  Fitting Soft-Voting Ensemble (LR + RF + LightGBM)...")
    ensemble = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=1.5, max_iter=1000, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=250, min_samples_leaf=2, n_jobs=-1, random_state=42)),
            (
                "lgbm",
                LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.06,
                    num_leaves=31,
                    colsample_bytree=0.85,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ],
        voting="soft",
        weights=[2, 1, 2],
        n_jobs=1,
    )
    ensemble.fit(X_train, y_train)

    ens_full = evaluate_model(ensemble, X_test, y_test, all_labels, le, disease_metadata)
    ens_partial = evaluate_model(ensemble, X_test_partial, y_test_partial, all_labels, le, disease_metadata)
    comparison_full["SoftVotingEnsemble"] = ens_full
    comparison_partial["SoftVotingEnsemble"] = ens_partial

    print(
        f"    {'SoftVotingEnsemble':18s} | Full Top-1: {ens_full['top1_accuracy']:.4f} "
        f"Top-3: {ens_full['top3_accuracy']:.4f} Top-5: {ens_full['top5_accuracy']:.4f} | "
        f"Partial(2-3 sym) Top-1: {ens_partial['top1_accuracy']:.4f} Top-3: {ens_partial['top3_accuracy']:.4f}"
    )

    prob_matrix, diag_weight = compute_diagnostic_profiles(X_train.to_numpy(), y_train, len(le.classes_))

    artifact = {
        "ensemble_model": ensemble,
        "label_encoder": le,
        "feature_columns": feature_cols,
        "symptom_prob_given_disease": prob_matrix,
        "symptom_diagnostic_weight": diag_weight,
    }
    joblib.dump(artifact, MODELS_DIR / "disease_model.joblib", compress=3)

    # Category counts summary for UI transparency
    category_counts: dict[str, int] = {}
    for d_name in le.classes_:
        cat = disease_metadata.get(d_name, {}).get("category", "Other")
        category_counts[cat] = category_counts.get(cat, 0) + 1

    metrics_payload = {
        "selected_model": "SoftVotingEnsemble (LogisticRegression + RandomForest + LightGBM)",
        "dataset_summary": {
            "total_diseases": int(len(le.classes_)),
            "total_symptoms": int(len(feature_cols)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "partial_test_samples": int(len(X_test_partial)),
            "category_counts": category_counts,
        },
        "full_test_metrics": ens_full,
        "partial_test_metrics": ens_partial,
        "model_comparison_full": {
            k: {m: v for m, v in stats.items() if m != "per_category"}
            for k, stats in comparison_full.items()
        },
        "model_comparison_partial": {
            k: {m: v for m, v in stats.items() if m != "per_category"}
            for k, stats in comparison_partial.items()
        },
    }

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved model artifact to {MODELS_DIR / 'disease_model.joblib'}")
    print(f"Saved evaluation benchmarks to {MODELS_DIR / 'metrics.json'}")

    from scripts.export_fast_model import main as export_fast_main
    export_fast_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
