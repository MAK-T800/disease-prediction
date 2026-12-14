import math
import unittest
import diabetes
from server import app


class DiabetesTests(unittest.TestCase):
    client = app.test_client()

    def post(self, **updates):
        data = dict(diabetes.SAMPLE, chest_pain=False, stroke_signs=False)
        return self.client.post("/api/diabetes/predict", json={**data, **updates})

    def test_module_form(self):
        page = self.client.get("/diabetes").get_data(as_text=True)
        for field in diabetes.SAMPLE:
            self.assertIn(f'name="{field}"', page)
        self.assertIn("/api/diabetes/predict", page)
        self.assertNotIn('name="chol"', page)

    def test_score(self):
        r = self.post().json
        self.assertEqual(set(r["contributions"]),set(diabetes.FIELDS))
        self.assertAlmostEqual(r["score"], 1/(1+math.exp(-r["baseline"]-sum(r["contributions"].values()))))

    def test_exclusions(self):
        for change in (dict(age=19),dict(age=80),dict(diagnosed=1),dict(pregnant=1),
                       dict(pregnant=None),dict(waist=0),dict(hypertension=True),dict(sex=.1)):
            self.assertEqual(self.post(**change).json["status"],"unsupported")

    def test_no_lab_inputs(self):
        for field in ["chol","glucose","hba1c"]:
            self.assertEqual(self.post(**{field:5}).status_code,400)

    def test_override(self):
        self.assertEqual(self.post(stroke_signs=True,age=10).json["status"], "emergency")

    def test_evaluation(self):
        report = self.client.get("/api/diabetes/model").json["report"]
        self.assertEqual(sum(report["groups"][g]["n"] for g in ["20-39","40-64","65-79"]), report["overall"]["n"])
        self.assertGreater(report["comparison"]["sensitivity"], report["overall"]["sensitivity"])
        self.assertLess(report["comparison"]["specificity"], report["overall"]["specificity"])
