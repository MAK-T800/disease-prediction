import math
import unittest
from server import app

class Lab(unittest.TestCase):
    client = app.test_client()

    def post(self, **changes):
        data = dict(age=54, sex=1, bp=132, chol=220, chest_pain=False, stroke_signs=False)
        return self.client.post("/api/cardiac/predict", json={**data, **changes})

    def test_ui(self):
        self.assertIn(b"Screening aid", self.client.get("/").data)

    def test_red_flags_first(self):
        for flag in ("chest_pain", "stroke_signs"):
            response = self.client.post("/api/cardiac/predict", json={flag:True}).json
            self.assertEqual(response["status"], "emergency")
            self.assertNotIn("score", response)

    def test_abstain(self):
        for bad in (dict(age=10), dict(age=99), dict(bp=None), dict(sex=.5), dict(chol=True)):
            self.assertEqual(self.post(**bad).json["status"], "unsupported")
        self.assertEqual(self.post(chest_pain=None).status_code, 400)
        self.assertEqual(self.post(identifier="x").status_code, 400)

    def test_explanation(self):
        r = self.post().json
        self.assertEqual(r["status"], "uncertain")
        self.assertAlmostEqual(r["score"], 1/(1+math.exp(-r["baseline"]-sum(r["contributions"].values()))))

    def test_report(self):
        r = self.client.get("/api/cardiac/model").json["report"]
        self.assertEqual(r["overall"]["n"], r["complete"]-r["matching_training_vectors"]-r["outside_after_overlap"])

