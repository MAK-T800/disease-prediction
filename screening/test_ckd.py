import math
import unittest

import ckd
from server import app


class KidneyTests(unittest.TestCase):
    client = app.test_client()

    def post(self, **changes):
        record = dict(ckd.SAMPLE, chest_pain=False, stroke_signs=False)
        return self.client.post("/api/ckd/predict", json={**record, **changes})

    def test_form(self):
        html = self.client.get("/ckd").text
        self.assertIn("/api/ckd/predict", html)
        for key in ckd.SAMPLE:
            self.assertIn(f'name="{key}"', html)
        self.assertNotIn('name="hypertension"',html)

    def test_reconstruct(self):
        r = self.post().json
        self.assertEqual(set(r["contributions"]), {"age","urea","creatinine"})
        self.assertAlmostEqual(r["score"],1/(1+math.exp(-r["baseline"]-sum(r["contributions"].values()))))

    def test_limits(self):
        for bad in (dict(age=18),dict(age=91),dict(age=38.5),dict(creatinine=None),
                    dict(urea=True),dict(creatinine=-1),dict(urea=500)):
            self.assertEqual(self.post(**bad).json["status"],"unsupported")

    def test_unexpected(self):
        for k in ("bun","hypertension","diabetes","sex"):
            self.assertEqual(self.post(**{k:1}).status_code,400)

    def test_emergency(self):
        r=self.post(chest_pain=True,urea=None).json
        self.assertEqual(r["status"],"emergency")
        self.assertNotIn("score",r)

    def test_folds(self):
        report=self.client.get("/api/ckd/model").json["report"]
        self.assertEqual(len(report["folds"]),5)
        self.assertEqual(sum(f["n"] for f in report["folds"]),351)
        self.assertEqual(report["counts"]["controls_with_either_history"],0)
