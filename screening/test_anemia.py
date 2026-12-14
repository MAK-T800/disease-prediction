import math
import unittest
import numpy as np
import anemia
from server import app


class AnemiaTests(unittest.TestCase):
    client = app.test_client()

    def post(self, **changes):
        data = dict(anemia.SAMPLE,chest_pain=False,stroke_signs=False)
        return self.client.post("/api/anemia/predict",json={**data,**changes})

    def test_label_boundaries(self):
        labels = anemia.low_hb(np.array([11.9,12.,12.9,13.]),np.array([0,0,1,1]))
        self.assertEqual(labels.tolist(),[True,False,True,False])

    def test_form(self):
        page = self.client.get("/anemia").text
        for name in anemia.SAMPLE:
            self.assertIn(f'name="{name}"',page)
        self.assertIn("/api/anemia/predict",page)
        self.assertIn("Low hemoglobin score",page)

    def test_eligibility(self):
        for invalid in (dict(pregnant=1),dict(pregnant=None),dict(age=19),dict(age=45),
                        dict(age=30.5),dict(sex=.5),dict(mcv=None),dict(iron=True),dict(rdw=0)):
            response = self.post(**invalid).json
            self.assertEqual(response["status"],"unsupported")
            self.assertNotIn("score",response)

    def test_no_target(self):
        self.assertEqual(self.post(hemoglobin=11).status_code,400)

    def test_emergency_priority(self):
        self.assertEqual(self.post(chest_pain=True,pregnant=1).json["status"],"emergency")

    def test_contributions(self):
        r=self.post().json
        self.assertEqual(set(r["contributions"]),set(anemia.FIELDS))
        self.assertAlmostEqual(r["score"],1/(1+math.exp(-r["baseline"]-sum(r["contributions"].values()))))

    def test_report(self):
        report=self.client.get("/api/anemia/model").json["report"]
        self.assertEqual(sum(report["groups"][k]["n"] for k in ("male","female")),report["overall"]["n"])
        self.assertLessEqual(report["overall"]["n"],report["test_2017_18"]["complete"])
        self.assertTrue(0<report["threshold"]<1)
