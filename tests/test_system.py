"""End-to-end automated test suite verifying dataset integrity, ML accuracy gates,
clinical domain predictions, NLP negation handling, and Flask REST API endpoints."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import app as flask_app  # noqa: E402
from ml.predictor import DiseasePredictor  # noqa: E402


class TestDiseasePredictionSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.processed_dir = BASE_DIR / "data" / "processed"
        cls.models_dir = BASE_DIR / "models"
        cls.predictor = DiseasePredictor(BASE_DIR)
        cls.client = flask_app.test_client()

    def test_dataset_integrity_and_domain_coverage(self) -> None:
        train_df = pd.read_csv(self.processed_dir / "train.csv")
        test_df = pd.read_csv(self.processed_dir / "test.csv")
        with open(self.processed_dir / "disease_metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        # No NaN or Unnamed columns
        self.assertFalse(train_df.isna().any().any())
        self.assertFalse(test_df.isna().any().any())
        self.assertFalse(any(str(c).startswith("Unnamed") for c in train_df.columns))

        feature_cols = [c for c in train_df.columns if c != "disease"]
        self.assertGreaterEqual(len(feature_cols), 150)
        self.assertGreaterEqual(len(meta), 65)

        cat_counts: dict[str, int] = {}
        for d_info in meta.values():
            cat = d_info["category"]
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

        self.assertGreaterEqual(cat_counts.get("Oncology (Cancer)", 0), 10)
        self.assertGreaterEqual(cat_counts.get("Brain & Neurological", 0), 10)
        self.assertGreaterEqual(cat_counts.get("Day-to-Day & Common", 0), 12)

    def test_model_accuracy_gates(self) -> None:
        with open(self.models_dir / "metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)

        full = metrics["full_test_metrics"]
        partial = metrics["partial_test_metrics"]

        self.assertGreaterEqual(full["top1_accuracy"], 0.88, f"Full Top-1 too low: {full}")
        self.assertGreaterEqual(full["top3_accuracy"], 0.95, f"Full Top-3 too low: {full}")
        self.assertGreaterEqual(partial["top3_accuracy"], 0.80, f"Partial Top-3 too low: {partial}")

    def test_day_to_day_flu_or_cold_prediction(self) -> None:
        res = self.predictor.predict(
            symptoms=["high_fever", "body_aches", "chills", "dry_cough", "fatigue"],
            top_k=5,
        )
        self.assertTrue(res["ok"])
        top2_diseases = [p["disease"] for p in res["predictions"][:2]]
        self.assertTrue(
            any(d in {"Influenza (Seasonal Flu)", "Common Cold"} for d in top2_diseases),
            f"Unexpected top-2 for Flu/Cold: {top2_diseases}",
        )
        self.assertEqual(res["predictions"][0]["category"], "Day-to-Day & Common")

    def test_oncology_lung_cancer_prediction(self) -> None:
        res = self.predictor.predict(
            symptoms=["cough", "coughing_up_blood", "weight_loss", "breathlessness", "chest_pain"],
            top_k=5,
        )
        self.assertTrue(res["ok"])
        top2 = res["predictions"][:2]
        self.assertIn("Lung Cancer", [p["disease"] for p in top2])
        lung_pred = next(p for p in top2 if p["disease"] == "Lung Cancer")
        self.assertEqual(lung_pred["category"], "Oncology (Cancer)")
        self.assertEqual(lung_pred["urgency_level"], "urgent_specialist")

    def test_brain_tumor_prediction(self) -> None:
        res = self.predictor.predict(
            symptoms=["morning_headache", "seizures", "vomiting", "blurred_and_distorted_vision", "gait_imbalance"],
            top_k=5,
        )
        self.assertTrue(res["ok"])
        top2_diseases = [p["disease"] for p in res["predictions"][:2]]
        self.assertIn("Brain Tumor (Intracranial Neoplasm)", top2_diseases)

    def test_stroke_emergency_triage(self) -> None:
        res = self.predictor.predict(
            symptoms=["unilateral_weakness", "facial_droop", "slurred_speech"],
            top_k=5,
        )
        self.assertTrue(res["ok"])
        top2_diseases = [p["disease"] for p in res["predictions"][:2]]
        self.assertIn("Ischemic Stroke / TIA", top2_diseases)
        self.assertEqual(res["triage"]["level"], "emergency")

    def test_parkinsons_neurological_prediction(self) -> None:
        res = self.predictor.predict(
            symptoms=["resting_tremor", "muscle_rigidity", "slowness_of_movement", "gait_imbalance"],
            top_k=5,
        )
        self.assertTrue(res["ok"])
        top2_diseases = [p["disease"] for p in res["predictions"][:2]]
        self.assertIn("Parkinson's Disease", top2_diseases)

    def test_nlp_free_text_and_negation_via_api(self) -> None:
        text = "I have been coughing up blood and losing weight without trying, but no fever and not vomiting"
        extract_resp = self.client.post("/api/extract-symptoms", json={"text": text})
        self.assertEqual(extract_resp.status_code, 200)
        ext = extract_resp.get_json()
        matched_slugs = {m["slug"] for m in ext["matched_symptoms"]}
        negated_slugs = {n["slug"] for n in ext["negated_symptoms"]}

        self.assertIn("coughing_up_blood", matched_slugs)
        self.assertIn("weight_loss", matched_slugs)
        self.assertNotIn("high_fever", matched_slugs)
        self.assertNotIn("vomiting", matched_slugs)
        self.assertIn("high_fever", negated_slugs)
        self.assertIn("vomiting", negated_slugs)

        pred_resp = self.client.post("/api/predict", json={"text": text, "top_k": 5})
        self.assertEqual(pred_resp.status_code, 200)
        pred_data = pred_resp.get_json()
        self.assertTrue(pred_data["ok"])
        top3 = [p["disease"] for p in pred_data["predictions"][:3]]
        self.assertIn("Lung Cancer", top3, f"Expected Lung Cancer in top 3 for hemoptysis+weight_loss, got {top3}")

    def test_all_flask_endpoints_schema(self) -> None:
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn(b"MedPredict ML", r_home.data)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json()["status"], "ok")

        r_sym = self.client.get("/api/symptoms")
        self.assertEqual(r_sym.status_code, 200)
        sym_json = r_sym.get_json()
        self.assertIn("symptoms", sym_json)
        self.assertIn("systems", sym_json)
        self.assertIn("presets", sym_json)

        r_info = self.client.get("/api/model-info")
        self.assertEqual(r_info.status_code, 200)
        info_json = r_info.get_json()
        self.assertIn("full_test_metrics", info_json)
        self.assertIn("partial_test_metrics", info_json)


if __name__ == "__main__":
    unittest.main()
