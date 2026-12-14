"""Unified inference, symptom attribution, and clinical red-flag triage engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np

from ml.clinical_catalog import BODY_SYSTEMS, CATEGORIES
from ml.nlp_extractor import SymptomNLPExtractor

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

URGENCY_RANK = {
    "routine_self_care": 0,
    "schedule_doctor": 1,
    "urgent_specialist": 2,
    "emergency": 3,
}

TRIAGE_COPY = {
    "emergency": {
        "title": "Immediate Emergency Evaluation Recommended",
        "message": (
            "Your symptom pattern includes high-risk emergency warning signs (such as possible stroke, "
            "meningitis/encephalitis, brain hemorrhage, or acute cardiac event). Call emergency services "
            "or go to the nearest emergency department immediately."
        ),
    },
    "urgent_specialist": {
        "title": "Prompt Specialist / Diagnostic Workup Advised",
        "message": (
            "Some reported symptoms or top differential possibilities (including potential oncology, "
            "neurological, or serious infectious conditions) warrant prompt evaluation by a physician "
            "or specialist within days for definitive diagnostic testing."
        ),
    },
    "schedule_doctor": {
        "title": "Schedule a Physician Appointment",
        "message": (
            "These symptoms warrant a standard clinical evaluation with a primary care doctor or "
            "specialist to confirm the cause and start targeted treatment."
        ),
    },
    "routine_self_care": {
        "title": "Routine Monitoring & Primary Care Follow-Up",
        "message": (
            "Your leading possibilities are commonly manageable day-to-day conditions. Rest, stay hydrated, "
            "and consult a doctor if symptoms worsen, persist, or new warning signs appear."
        ),
    },
}

DISCLAIMER_TEXT = (
    "Medical Disclaimer: This machine learning tool is strictly for educational and informational "
    "symptom screening. It CANNOT diagnose cancer, neurological disorders, or any medical condition. "
    "Always consult a licensed physician or emergency medical services for diagnosis and treatment."
)


class _SimpleLabelEncoder:
    """Lightweight label holder avoiding 435MB joblib unpickling at server startup."""

    def __init__(self, classes: np.ndarray) -> None:
        self.classes_ = classes


class DiseasePredictor:
    """Loads the compact vectorized ensemble artifact and runs unified symptom-to-disease inference."""

    def __init__(self, base_dir: Path | None = None) -> None:
        root = base_dir or BASE_DIR
        self.model_path = root / "models" / "disease_model.joblib"
        self.fast_model_path = root / "models" / "disease_model_fast.npz"
        self.metrics_path = root / "models" / "metrics.json"
        self.metadata_path = root / "data" / "processed" / "disease_metadata.json"
        self.catalog_path = root / "data" / "processed" / "symptom_catalog.json"
        self._lazy_ensemble: Any = None

        if self.fast_model_path.exists():
            with np.load(self.fast_model_path, allow_pickle=False) as npz:
                self.label_encoder: Any = _SimpleLabelEncoder(npz["classes"])
                self.feature_columns: list[str] = [str(s) for s in npz["feature_columns"].tolist()]
                self.prob_given_disease: np.ndarray = npz["symptom_prob_given_disease"]
                self.diag_weight: np.ndarray = npz["symptom_diagnostic_weight"]
                self._fast = {
                    k: npz[k]
                    for k in (
                        "weights", "lr_coef", "lr_bias",
                        "rf_feat", "rf_left", "rf_right", "rf_leaf_id", "rf_roots", "rf_leaves", "rf_max_depth",
                        "gb_feat", "gb_left", "gb_right", "gb_roots", "gb_leaf_val", "gb_max_depth",
                    )
                }
        else:
            artifact = joblib.load(self.model_path)
            self._lazy_ensemble = artifact["ensemble_model"]
            self.label_encoder = artifact["label_encoder"]
            self.feature_columns = list(artifact["feature_columns"])
            self.prob_given_disease = artifact["symptom_prob_given_disease"]
            self.diag_weight = artifact["symptom_diagnostic_weight"]
            self._fast = None

        self.feature_index = {slug: i for i, slug in enumerate(self.feature_columns)}

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.disease_metadata: dict[str, dict[str, Any]] = json.load(f)

        with open(self.catalog_path, "r", encoding="utf-8") as f:
            self.symptom_catalog: list[dict[str, Any]] = json.load(f)

        self.slug_to_symptom = {item["slug"]: item for item in self.symptom_catalog}
        self.nlp_extractor = SymptomNLPExtractor(self.symptom_catalog)

        if self.metrics_path.exists():
            with open(self.metrics_path, "r", encoding="utf-8") as f:
                self.model_metrics: dict[str, Any] = json.load(f)
        else:
            self.model_metrics = {}

    @property
    def ensemble(self) -> Any:
        """Lazy-load full sklearn VotingClassifier only for offline build scripts."""
        if self._lazy_ensemble is None:
            self._lazy_ensemble = joblib.load(self.model_path)["ensemble_model"]
        return self._lazy_ensemble

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        return exps / np.sum(exps)

    def _predict_proba_fast(self, x_bin: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of LR + 250 RF trees + 13,200 LightGBM trees in <1ms & <30MB RAM."""
        f = self._fast
        assert f is not None
        # 1) Multinomial Logistic Regression
        lr_probs = self._softmax(f["lr_coef"] @ x_bin.astype(np.float32) + f["lr_bias"])

        # 2) Random Forest (250 trees traversed simultaneously)
        rf_idx = f["rf_roots"].copy()
        for _ in range(int(f["rf_max_depth"][0])):
            rf_idx = np.where(x_bin[f["rf_feat"][rf_idx]], f["rf_right"][rf_idx], f["rf_left"][rf_idx])
        rf_probs = f["rf_leaves"][f["rf_leaf_id"][rf_idx]].mean(axis=0)

        # 3) LightGBM (13,200 trees traversed simultaneously)
        gb_idx = f["gb_roots"].copy()
        for _ in range(int(f["gb_max_depth"][0])):
            gb_idx = np.where(x_bin[f["gb_feat"][gb_idx]], f["gb_right"][gb_idx], f["gb_left"][gb_idx])
        n_classes = len(self.label_encoder.classes_)
        gb_raw = f["gb_leaf_val"][gb_idx].reshape(-1, n_classes).sum(axis=0)
        gb_probs = self._softmax(gb_raw)

        wl, wf, wg = float(f["weights"][0]), float(f["weights"][1]), float(f["weights"][2])
        return (wl * lr_probs + wf * rf_probs + wg * gb_probs) / (wl + wf + wg)

    def extract_symptoms_from_text(self, text: str) -> dict[str, Any]:
        """Run NLP symptom extraction + negation detection on user text."""
        extracted = self.nlp_extractor.extract(text)
        return {
            "matched_symptoms": [
                {
                    "slug": slug,
                    "label": self.slug_to_symptom.get(slug, {}).get("label", slug),
                    "system": self.slug_to_symptom.get(slug, {}).get("system", "Systemic & General"),
                }
                for slug in extracted["matched_symptoms"]
            ],
            "negated_symptoms": [
                {
                    "slug": slug,
                    "label": self.slug_to_symptom.get(slug, {}).get("label", slug),
                }
                for slug in extracted["negated_symptoms"]
            ],
        }

    def _evaluate_red_flags(
        self, active_set: set[str], top_predictions: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        """Evaluate explicit clinical red-flag rules and top-differential urgency."""
        alerts: list[dict[str, str]] = []
        level = "routine_self_care"

        def bump(new_level: str) -> None:
            nonlocal level
            if URGENCY_RANK[new_level] > URGENCY_RANK[level]:
                level = new_level

        # 1) Stroke FAST emergency rule
        stroke_signs = {"unilateral_weakness", "facial_droop", "slurred_speech", "difficulty_speaking_aphasia"}
        if len(active_set & stroke_signs) >= 2:
            bump("emergency")
            alerts.append(
                {
                    "severity": "emergency",
                    "code": "stroke_fast",
                    "title": "Acute Stroke Warning Signs (FAST)",
                    "detail": "Combination of sudden facial droop, one-sided weakness, or speech impairment requires immediate emergency stroke care.",
                }
            )

        # 2) Meningitis / Encephalitis CNS infection rule
        if "high_fever" in active_set and (active_set & {"stiff_neck", "seizures", "confusion_disorientation", "altered_sensorium"}):
            bump("emergency")
            alerts.append(
                {
                    "severity": "emergency",
                    "code": "cns_infection",
                    "title": "Acute Brain / Meningeal Inflammation Warning",
                    "detail": "High fever paired with stiff neck, seizures, or confusion requires urgent emergency neurological assessment.",
                }
            )

        # 3) Acute Cardiac emergency rule
        if "chest_pain" in active_set and (active_set & {"breathlessness", "sweating", "heart_palpitations"}):
            bump("emergency")
            alerts.append(
                {
                    "severity": "emergency",
                    "code": "acute_cardiac",
                    "title": "Acute Chest Pain Warning",
                    "detail": "Chest pain accompanied by shortness of breath or sweating requires immediate emergency cardiac evaluation.",
                }
            )

        # 4) Severe Consciousness / Coma rule
        if "coma" in active_set or ({"headache", "unilateral_weakness", "altered_sensorium"} <= active_set):
            bump("emergency")
            alerts.append(
                {
                    "severity": "emergency",
                    "code": "neuro_emergency",
                    "title": "Critical Neurological Deficit",
                    "detail": "Altered consciousness or focal neurological deficits require immediate emergency evaluation.",
                }
            )

        # 5) Urgent Oncology / Neurological screening red flags
        urgent_flags = {
            "seizures": "New or recurrent seizures require urgent neurological assessment and brain imaging/EEG.",
            "coughing_up_blood": "Coughing up blood (hemoptysis) requires prompt pulmonary/oncology evaluation and chest imaging.",
            "blood_in_stool": "Rectal bleeding or blood in stool warrants prompt gastroenterological evaluation.",
            "blood_in_urine": "Visible blood in urine warrants prompt urological workup.",
            "breast_lump": "A new breast lump or thickening should be promptly evaluated with clinical imaging.",
            "changing_skin_mole": "An evolving or asymmetric skin mole should be promptly examined by a dermatologist.",
            "painless_lymph_node_swelling": "Persistent painless swollen lymph nodes merit prompt hematology/physician review.",
        }
        for slug, detail in urgent_flags.items():
            if slug in active_set:
                bump("urgent_specialist")
                alerts.append(
                    {
                        "severity": "urgent_specialist",
                        "code": f"flag_{slug}",
                        "title": f"Red-Flag Symptom: {self.slug_to_symptom.get(slug, {}).get('label', slug)}",
                        "detail": detail,
                    }
                )

        # 6) Factor in top predicted conditions' clinical urgency when probability is substantial
        if top_predictions:
            lead = top_predictions[0]
            if lead["probability"] >= 25.0:
                bump(lead["urgency_level"])
            elif lead["probability"] >= 15.0 and lead["urgency_level"] in {"emergency", "urgent_specialist"}:
                bump("schedule_doctor" if lead["urgency_level"] == "urgent_specialist" else "urgent_specialist")

            # Check #2 prediction if it's an emergency with strong probability
            if len(top_predictions) > 1 and top_predictions[1]["urgency_level"] == "emergency" and top_predictions[1]["probability"] >= 20.0:
                bump("emergency")

        recommended_specialist = (
            "Emergency Medicine (Call Emergency Services)"
            if level == "emergency"
            else (top_predictions[0]["specialist"] if top_predictions else "General Physician")
        )

        triage = {
            "level": level,
            "title": TRIAGE_COPY[level]["title"],
            "message": TRIAGE_COPY[level]["message"],
            "recommended_specialist": recommended_specialist,
            "red_flag_alerts": alerts,
        }
        return triage, alerts

    @staticmethod
    def _confidence_label(prob_pct: float) -> str:
        if prob_pct >= 45.0:
            return "High"
        if prob_pct >= 18.0:
            return "Moderate"
        return "Possible / Low"

    def predict(
        self,
        symptoms: list[str] | None = None,
        text: str = "",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run unified inference from structured symptom slugs and/or free-text input."""
        top_k = max(1, min(int(top_k), len(self.label_encoder.classes_)))
        picker_valid = [s for s in (symptoms or []) if s in self.feature_index]
        picker_set = set(picker_valid)

        extracted = self.nlp_extractor.extract(text) if text and text.strip() else {
            "matched_symptoms": [],
            "negated_symptoms": [],
            "matched_details": [],
        }
        matched_from_text = [s for s in extracted["matched_symptoms"] if s in self.feature_index]
        negated_from_text = [s for s in extracted["negated_symptoms"] if s in self.feature_index]
        negated_set = set(negated_from_text)

        # Explicit picker clicks override text negation; text matches exclude negated symptoms.
        active_set = picker_set | (set(matched_from_text) - negated_set)
        active_symptoms = sorted(active_set)

        if not active_symptoms:
            return {
                "ok": False,
                "error": "Please select at least one symptom or describe your symptoms in text.",
                "active_symptoms": [],
                "extracted_from_text": [],
                "negated_from_text": [
                    {"slug": s, "label": self.slug_to_symptom.get(s, {}).get("label", s)}
                    for s in negated_from_text
                ],
                "disclaimer": DISCLAIMER_TEXT,
            }

        if self._fast is not None:
            x_bin = np.zeros(len(self.feature_columns), dtype=np.int8)
            for slug in active_symptoms:
                x_bin[self.feature_index[slug]] = 1
            probs = self._predict_proba_fast(x_bin)
        else:
            vec = np.zeros((1, len(self.feature_columns)), dtype=np.float32)
            for slug in active_symptoms:
                vec[0, self.feature_index[slug]] = 1.0
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                probs = self.ensemble.predict_proba(vec)[0]
        class_names = self.label_encoder.classes_

        # Aggregate full probability mass across clinical categories
        cat_totals = {cat: 0.0 for cat in CATEGORIES}
        for idx, d_name in enumerate(class_names):
            cat = self.disease_metadata.get(d_name, {}).get("category", "Day-to-Day & Common")
            cat_totals[cat] = cat_totals.get(cat, 0.0) + float(probs[idx])

        category_distribution = [
            {"category": cat, "probability": round(val * 100.0, 1)}
            for cat, val in sorted(cat_totals.items(), key=lambda kv: kv[1], reverse=True)
        ]

        # Build Top-K differential cards
        sorted_indices = np.argsort(probs)[::-1]
        predictions: list[dict[str, Any]] = []
        for rank, cls_idx in enumerate(sorted_indices[:top_k], start=1):
            d_name = str(class_names[cls_idx])
            prob_pct = round(float(probs[cls_idx]) * 100.0, 1)
            meta = self.disease_metadata.get(d_name, {})

            # Supporting symptoms (active symptoms ranked by diagnostic weight for this disease)
            matched_items = []
            for slug in active_symptoms:
                f_idx = self.feature_index[slug]
                w = float(self.diag_weight[cls_idx, f_idx])
                prev = float(self.prob_given_disease[cls_idx, f_idx])
                if prev >= 0.08:
                    matched_items.append(
                        {
                            "slug": slug,
                            "label": self.slug_to_symptom.get(slug, {}).get("label", slug),
                            "weight_score": round(w, 3),
                            "prevalence": round(prev * 100.0, 0),
                        }
                    )
            matched_items.sort(key=lambda item: item["weight_score"], reverse=True)

            # Missing hallmark symptoms to refine the differential (non-active, non-negated, prevalence >= 45%)
            missing_candidates = []
            for f_idx, slug in enumerate(self.feature_columns):
                if slug in active_set or slug in negated_set:
                    continue
                prev = float(self.prob_given_disease[cls_idx, f_idx])
                if prev >= 0.45:
                    missing_candidates.append(
                        {
                            "slug": slug,
                            "label": self.slug_to_symptom.get(slug, {}).get("label", slug),
                            "prevalence": round(prev * 100.0, 0),
                            "weight_score": float(self.diag_weight[cls_idx, f_idx]),
                        }
                    )
            missing_candidates.sort(key=lambda item: (item["weight_score"], item["prevalence"]), reverse=True)
            missing_key = [
                {"slug": m["slug"], "label": m["label"], "prevalence": m["prevalence"]}
                for m in missing_candidates[:3]
            ]

            predictions.append(
                {
                    "rank": rank,
                    "disease": d_name,
                    "probability": prob_pct,
                    "confidence_label": self._confidence_label(prob_pct),
                    "category": meta.get("category", "Day-to-Day & Common"),
                    "secondary_tag": meta.get("secondary_tag"),
                    "urgency_level": meta.get("urgency_level", "schedule_doctor"),
                    "specialist": meta.get("specialist", "General Physician"),
                    "description": meta.get("description", ""),
                    "precautions": meta.get("precautions", []),
                    "matched_symptoms": matched_items,
                    "missing_key_symptoms": missing_key,
                }
            )

        # Serious condition screening watch (Oncology or Brain & Neurological with >= 5% probability)
        specialist_watch: list[dict[str, Any]] = []
        for cls_idx in sorted_indices[:10]:
            prob_pct = round(float(probs[cls_idx]) * 100.0, 1)
            if prob_pct < 5.0:
                break
            d_name = str(class_names[cls_idx])
            meta = self.disease_metadata.get(d_name, {})
            cat = meta.get("category", "")
            if cat in {"Oncology (Cancer)", "Brain & Neurological"} or meta.get("secondary_tag") == "Brain & Neurological":
                specialist_watch.append(
                    {
                        "disease": d_name,
                        "category": cat,
                        "probability": prob_pct,
                        "urgency_level": meta.get("urgency_level", "urgent_specialist"),
                        "specialist": meta.get("specialist", "Specialist"),
                    }
                )

        triage, _ = self._evaluate_red_flags(active_set, predictions)

        return {
            "ok": True,
            "active_symptoms": [
                {
                    "slug": s,
                    "label": self.slug_to_symptom.get(s, {}).get("label", s),
                    "system": self.slug_to_symptom.get(s, {}).get("system", "Systemic & General"),
                }
                for s in active_symptoms
            ],
            "extracted_from_text": [
                {"slug": s, "label": self.slug_to_symptom.get(s, {}).get("label", s)}
                for s in matched_from_text
            ],
            "negated_from_text": [
                {"slug": s, "label": self.slug_to_symptom.get(s, {}).get("label", s)}
                for s in negated_from_text
            ],
            "triage": triage,
            "category_distribution": category_distribution,
            "predictions": predictions,
            "specialist_watch": specialist_watch[:5],
            "disclaimer": DISCLAIMER_TEXT,
        }

    def get_symptoms_payload(self) -> dict[str, Any]:
        """Return symptom catalog, body systems, and 1-click clinical test presets."""
        presets = [
            {
                "id": "flu",
                "title": "Seasonal Flu (Day-to-Day)",
                "category": "Day-to-Day & Common",
                "symptoms": ["high_fever", "body_aches", "chills", "dry_cough", "fatigue"],
                "text": "I came down suddenly with a high fever, body aches, chills, dry cough, and fatigue.",
            },
            {
                "id": "brain_tumor",
                "title": "Brain Tumor Screening (Neuro-Oncology)",
                "category": "Oncology (Cancer)",
                "symptoms": ["morning_headache", "seizures", "vomiting", "blurred_and_distorted_vision", "gait_imbalance"],
                "text": "Waking up with worsening headaches in the morning, vomiting, blurry vision, losing my balance, and had a seizure.",
            },
            {
                "id": "stroke",
                "title": "Ischemic Stroke Warning (Emergency)",
                "category": "Brain & Neurological",
                "symptoms": ["unilateral_weakness", "facial_droop", "slurred_speech", "gait_imbalance"],
                "text": "Sudden weakness on one side, drooping face, slurred speech, and trouble walking straight.",
            },
            {
                "id": "lung_cancer",
                "title": "Lung Cancer Screening (Oncology)",
                "category": "Oncology (Cancer)",
                "symptoms": ["cough", "coughing_up_blood", "weight_loss", "breathlessness", "chest_pain"],
                "text": "Persistent cough, coughing up blood, unexplained weight loss, shortness of breath, and chest pain.",
            },
            {
                "id": "parkinsons",
                "title": "Parkinson's Disease (Neurological)",
                "category": "Brain & Neurological",
                "symptoms": ["resting_tremor", "muscle_rigidity", "slowness_of_movement", "gait_imbalance"],
                "text": "Hands shaking at rest, muscle rigidity, moving slowly, and shuffling walk.",
            },
            {
                "id": "colorectal",
                "title": "Colorectal Screening (Oncology)",
                "category": "Oncology (Cancer)",
                "symptoms": ["blood_in_stool", "persistent_change_in_bowel_habits", "weight_loss", "abdominal_pain", "fatigue"],
                "text": "Noticed blood in stool, persistent change in bowel habits, abdominal pain, fatigue, and losing weight.",
            },
            {
                "id": "meningitis",
                "title": "Acute Meningitis (Emergency)",
                "category": "Brain & Neurological",
                "symptoms": ["high_fever", "stiff_neck", "headache", "photophobia", "vomiting"],
                "text": "Severe headache, high fever, stiff neck, bright light hurts my eyes, and vomiting.",
            },
        ]
        return {
            "systems": BODY_SYSTEMS,
            "categories": CATEGORIES,
            "symptoms": self.symptom_catalog,
            "presets": presets,
        }
