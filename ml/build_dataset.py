"""Clean public symptom-disease CSVs, augment with Oncology/Neurological/Day-to-Day diseases,
and export balanced train/test/partial-test datasets plus rich JSON metadata."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.clinical_catalog import (  # noqa: E402
    AUGMENTED_DISEASES,
    AUGMENTED_SYMPTOMS,
    BASE_DISEASE_METADATA,
    BODY_SYSTEMS,
    CATEGORIES,
    format_symptom_label,
    infer_body_system,
    infer_default_severity,
    normalize_disease_name,
    normalize_symptom_slug,
)

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RANDOM_SEED = 42
SAMPLES_PER_DISEASE = 160


def load_and_clean_raw_matrix(csv_path: Path) -> pd.DataFrame:
    """Load Training.csv or Testing.csv, drop Unnamed columns, normalize slugs and disease names."""
    df = pd.read_csv(csv_path)
    keep_cols = [c for c in df.columns if not str(c).startswith("Unnamed") and df[c].notna().any()]
    df = df.loc[:, keep_cols].copy()

    if "prognosis" not in df.columns:
        raise ValueError(f"'prognosis' column missing in {csv_path}")

    prognosis_clean = df["prognosis"].astype(str).map(normalize_disease_name)
    feature_df = df.drop(columns=["prognosis"]).copy()

    # Merge any columns that normalize to the same canonical symptom slug via max().
    grouped: dict[str, np.ndarray] = {}
    for col in feature_df.columns:
        slug = normalize_symptom_slug(col)
        vals = pd.to_numeric(feature_df[col], errors="coerce").fillna(0).astype(np.int8).to_numpy()
        vals = (vals > 0).astype(np.int8)
        if slug in grouped:
            grouped[slug] = np.maximum(grouped[slug], vals)
        else:
            grouped[slug] = vals

    cleaned = pd.DataFrame(grouped)
    cleaned["disease"] = prognosis_clean.to_numpy()
    return cleaned


def load_raw_descriptions_and_precautions() -> tuple[dict[str, str], dict[str, list[str]], dict[str, int]]:
    """Load optional MasterData CSVs (no header rows in itachi9604 mirror) cleanly."""
    descriptions: dict[str, str] = {}
    precautions: dict[str, list[str]] = {}
    severities: dict[str, int] = {}

    desc_path = RAW_DIR / "symptom_Description.csv"
    if desc_path.exists():
        raw_desc = pd.read_csv(desc_path, header=None)
        for row in raw_desc.itertuples(index=False):
            if len(row) >= 2 and pd.notna(row[0]) and pd.notna(row[1]):
                d_name = normalize_disease_name(str(row[0]))
                if d_name.lower() == "disease":
                    continue
                descriptions[d_name] = str(row[1]).strip()

    prec_path = RAW_DIR / "symptom_precaution.csv"
    if prec_path.exists():
        raw_prec = pd.read_csv(prec_path, header=None)
        for row in raw_prec.itertuples(index=False):
            if len(row) >= 2 and pd.notna(row[0]):
                d_name = normalize_disease_name(str(row[0]))
                if d_name.lower() == "disease":
                    continue
                items = [
                    str(v).strip().capitalize()
                    for v in row[1:]
                    if pd.notna(v) and str(v).strip()
                ]
                if items:
                    precautions[d_name] = items

    sev_path = RAW_DIR / "symptom_severity.csv"
    if sev_path.exists():
        raw_sev = pd.read_csv(sev_path, header=None)
        for row in raw_sev.itertuples(index=False):
            if len(row) >= 2 and pd.notna(row[0]) and pd.notna(row[1]):
                slug = normalize_symptom_slug(str(row[0]))
                try:
                    severities[slug] = int(float(row[1]))
                except ValueError:
                    continue

    return descriptions, precautions, severities


def synthesize_samples_from_profile(
    disease_name: str,
    core_probs: dict[str, float],
    secondary_probs: dict[str, float],
    all_symptoms: list[str],
    symptom_to_idx: dict[str, int],
    rng: np.random.Generator,
    n_full: int = 95,
    n_partial: int = 65,
    noise_rate: float = 0.004,
) -> list[np.ndarray]:
    """Generate realistic full and partial multi-symptom binary vectors for one disease."""
    n_features = len(all_symptoms)
    rows: list[np.ndarray] = []

    core_items = [(symptom_to_idx[s], p) for s, p in core_probs.items() if s in symptom_to_idx]
    sec_items = [(symptom_to_idx[s], p) for s, p in secondary_probs.items() if s in symptom_to_idx]
    all_profile_items = core_items + sec_items
    profile_indices = [idx for idx, _ in all_profile_items]
    profile_weights = np.array([p for _, p in all_profile_items], dtype=float)
    profile_weights = profile_weights / profile_weights.sum()

    # 1) Full-presentation samples (typical multi-symptom clinical visit)
    for _ in range(n_full):
        vec = np.zeros(n_features, dtype=np.int8)
        for idx, p in all_profile_items:
            if rng.random() < p:
                vec[idx] = 1
        # Add very sparse background noise so the classifier handles incidental co-symptoms
        if noise_rate > 0:
            noise_mask = rng.random(n_features) < noise_rate
            vec[noise_mask] = 1
        # Guarantee at least 2 core/profile symptoms are present
        if vec[profile_indices].sum() < 2:
            chosen = rng.choice(profile_indices, size=min(3, len(profile_indices)), replace=False, p=profile_weights)
            vec[chosen] = 1
        rows.append(vec)

    # 2) Partial-presentation samples (2 to 4 symptoms — mimics real user symptom-checker queries)
    core_indices = [idx for idx, _ in core_items] if core_items else profile_indices
    core_weights = np.array([p for _, p in core_items], dtype=float) if core_items else profile_weights
    core_weights = core_weights / core_weights.sum()

    for _ in range(n_partial):
        vec = np.zeros(n_features, dtype=np.int8)
        k_target = int(rng.integers(2, min(5, len(profile_indices)) + 1))
        # Favor core symptoms so partial queries remain clinically recognizable
        k_core = min(len(core_indices), max(2, k_target - 1))
        chosen_core = rng.choice(core_indices, size=k_core, replace=False, p=core_weights)
        vec[chosen_core] = 1

        remaining = k_target - int(vec.sum())
        if remaining > 0 and len(profile_indices) > k_core:
            avail = [i for i in profile_indices if vec[i] == 0]
            if avail:
                avail_w = np.array(
                    [dict(all_profile_items)[i] for i in avail], dtype=float
                )
                avail_w = avail_w / avail_w.sum()
                extra = rng.choice(avail, size=min(remaining, len(avail)), replace=False, p=avail_w)
                vec[extra] = 1
        rows.append(vec)

    return rows


def build_partial_test_set(test_df: pd.DataFrame, feature_cols: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Create a realistic short-query test set (2 to 3 symptoms per case) derived solely from held-out test_df."""
    X = test_df[feature_cols].to_numpy(copy=True)
    for i in range(X.shape[0]):
        active = np.flatnonzero(X[i] == 1)
        if len(active) > 3:
            k_keep = int(rng.integers(2, 4))  # 2 or 3 symptoms
            keep = rng.choice(active, size=k_keep, replace=False)
            X[i, :] = 0
            X[i, keep] = 1
    out = pd.DataFrame(X, columns=feature_cols)
    out["disease"] = test_df["disease"].to_numpy()
    return out


def main() -> int:
    rng = np.random.default_rng(RANDOM_SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_raw_path = RAW_DIR / "Training.csv"
    test_raw_path = RAW_DIR / "Testing.csv"
    if not train_raw_path.exists() or not test_raw_path.exists():
        raise FileNotFoundError("Raw Training.csv / Testing.csv not found. Run scripts/fetch_public_data.py first.")

    raw_train = load_and_clean_raw_matrix(train_raw_path)
    raw_test = load_and_clean_raw_matrix(test_raw_path)
    raw_combined = pd.concat([raw_train, raw_test], ignore_index=True)

    raw_symptom_cols = sorted([c for c in raw_combined.columns if c != "disease"])

    # Collect all unified symptoms: base normalized symptoms + augmented catalog symptoms + any profile symptoms.
    all_symptom_set = set(raw_symptom_cols) | set(AUGMENTED_SYMPTOMS.keys())
    for spec in AUGMENTED_DISEASES.values():
        all_symptom_set.update(spec["core_symptoms"].keys())
        all_symptom_set.update(spec["secondary_symptoms"].keys())

    all_symptoms = sorted(all_symptom_set)
    symptom_to_idx = {s: i for i, s in enumerate(all_symptoms)}

    print(f"Unified symptom vocabulary: {len(all_symptoms)} symptoms "
          f"({len(raw_symptom_cols)} base + {len(all_symptoms) - len(raw_symptom_cols)} newly added)")

    raw_descriptions, raw_precautions, raw_severities = load_raw_descriptions_and_precautions()

    all_vectors: list[np.ndarray] = []
    all_labels: list[str] = []
    disease_metadata: dict[str, dict[str, Any]] = {}

    # 1) Process the 41 base public diseases using empirical symptom profiles (deduplicated + realistic variation).
    base_diseases = sorted(raw_combined["disease"].unique().tolist())
    for disease_name in base_diseases:
        sub = raw_combined.loc[raw_combined["disease"] == disease_name, raw_symptom_cols]
        # Empirical prevalence of each symptom in this public disease
        probs = sub.mean(axis=0)
        active_probs = probs[probs > 0.05]

        core_probs: dict[str, float] = {}
        sec_probs: dict[str, float] = {}
        for slug, p in active_probs.items():
            # Slightly soften 1.0 deterministic patterns (to 0.88-0.93) so models generalize beyond exact templates
            clipped = float(np.clip(p * 0.92, 0.25, 0.93))
            if p >= 0.70:
                core_probs[slug] = clipped
            else:
                sec_probs[slug] = clipped

        if not core_probs:
            core_probs = {s: float(np.clip(p, 0.55, 0.90)) for s, p in active_probs.items()}

        # Preserve unique deduplicated public patterns directly, then fill up to SAMPLES_PER_DISEASE
        unique_sub = sub.drop_duplicates()
        kept_public = 0
        for _, row in unique_sub.iterrows():
            vec = np.zeros(len(all_symptoms), dtype=np.int8)
            for col in raw_symptom_cols:
                if row[col] == 1:
                    vec[symptom_to_idx[col]] = 1
            if vec.sum() >= 2:
                all_vectors.append(vec)
                all_labels.append(disease_name)
                kept_public += 1

        remaining = max(0, SAMPLES_PER_DISEASE - kept_public)
        n_full = int(remaining * 0.56)
        n_partial = remaining - n_full
        synth_rows = synthesize_samples_from_profile(
            disease_name=disease_name,
            core_probs=core_probs,
            secondary_probs=sec_probs,
            all_symptoms=all_symptoms,
            symptom_to_idx=symptom_to_idx,
            rng=rng,
            n_full=n_full,
            n_partial=n_partial,
            noise_rate=0.003,
        )
        all_vectors.extend(synth_rows)
        all_labels.extend([disease_name] * len(synth_rows))

        meta_base = BASE_DISEASE_METADATA.get(
            disease_name,
            {
                "category": "Day-to-Day & Common",
                "urgency_level": "schedule_doctor",
                "specialist": "General Physician",
            },
        )
        disease_metadata[disease_name] = {
            "disease": disease_name,
            "category": meta_base["category"],
            "urgency_level": meta_base["urgency_level"],
            "specialist": meta_base["specialist"],
            "source": "public_base_cleaned",
            "description": raw_descriptions.get(
                disease_name,
                f"{disease_name} is a clinical condition requiring evaluation by a qualified healthcare professional.",
            ),
            "precautions": raw_precautions.get(
                disease_name,
                [
                    "Consult a healthcare professional for proper clinical diagnosis",
                    "Monitor symptom progression and note any red-flag changes",
                    "Rest, stay hydrated, and avoid unprescribed medications",
                    "Seek urgent medical attention if symptoms escalate suddenly",
                ],
            ),
        }

    # 2) Process the 25 augmented Oncology, Brain/Neurological, and Day-to-Day diseases.
    for disease_name, spec in AUGMENTED_DISEASES.items():
        synth_rows = synthesize_samples_from_profile(
            disease_name=disease_name,
            core_probs=spec["core_symptoms"],
            secondary_probs=spec["secondary_symptoms"],
            all_symptoms=all_symptoms,
            symptom_to_idx=symptom_to_idx,
            rng=rng,
            n_full=95,
            n_partial=SAMPLES_PER_DISEASE - 95,
            noise_rate=0.003,
        )
        all_vectors.extend(synth_rows)
        all_labels.extend([disease_name] * len(synth_rows))

        meta_entry: dict[str, Any] = {
            "disease": disease_name,
            "category": spec["category"],
            "urgency_level": spec["urgency_level"],
            "specialist": spec["specialist"],
            "source": "clinical_augmented",
            "description": spec["description"],
            "precautions": spec["precautions"],
        }
        if "secondary_tag" in spec:
            meta_entry["secondary_tag"] = spec["secondary_tag"]
        disease_metadata[disease_name] = meta_entry

    # Assemble full DataFrame
    X_full = np.vstack(all_vectors)
    full_df = pd.DataFrame(X_full, columns=all_symptoms)
    full_df["disease"] = all_labels

    # Stratified 80 / 20 train / test split
    train_df, test_df = train_test_split(
        full_df,
        test_size=0.20,
        stratify=full_df["disease"],
        random_state=RANDOM_SEED,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    test_partial_df = build_partial_test_set(test_df, all_symptoms, rng)

    # Save processed CSVs
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)
    test_partial_df.to_csv(PROCESSED_DIR / "test_partial.csv", index=False)

    # Build symptom catalog JSON
    symptom_catalog: list[dict[str, Any]] = []
    for slug in all_symptoms:
        symptom_catalog.append(
            {
                "slug": slug,
                "label": format_symptom_label(slug),
                "system": infer_body_system(slug),
                "severity": raw_severities.get(slug, infer_default_severity(slug)),
            }
        )
    symptom_catalog.sort(key=lambda item: (BODY_SYSTEMS.index(item["system"]) if item["system"] in BODY_SYSTEMS else 99, item["label"]))

    with open(PROCESSED_DIR / "disease_metadata.json", "w", encoding="utf-8") as f:
        json.dump(disease_metadata, f, indent=2)

    with open(PROCESSED_DIR / "symptom_catalog.json", "w", encoding="utf-8") as f:
        json.dump(symptom_catalog, f, indent=2)

    # Print clean summary
    cat_counts = {c: 0 for c in CATEGORIES}
    for m in disease_metadata.values():
        cat_counts[m["category"]] = cat_counts.get(m["category"], 0) + 1

    print(f"\nDataset build complete:")
    print(f"  Total diseases : {len(disease_metadata)}")
    for cat, cnt in cat_counts.items():
        print(f"    - {cat}: {cnt}")
    print(f"  Total symptoms : {len(all_symptoms)}")
    print(f"  Train rows     : {len(train_df):,}")
    print(f"  Test rows      : {len(test_df):,}")
    print(f"  Partial test   : {len(test_partial_df):,} (avg symptoms/row: {test_partial_df[all_symptoms].sum(axis=1).mean():.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
