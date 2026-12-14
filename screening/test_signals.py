import math
import unittest
from server import app


class SignalTests(unittest.TestCase):
    client = app.test_client()

    def payload(self,kind,key="0"):
        example = self.client.get(f"/api/{kind}/examples").json[key]
        example.pop("source")
        return dict(example,chest_pain=False,stroke_signs=False)

    def test_both_classes(self):
        for kind in ("ecg","eeg"):
            for key in ("0","1"):
                r = self.client.post(f"/api/{kind}/predict",json=self.payload(kind,key)).json
                self.assertTrue(0<=r["score"]<=1)
                self.assertAlmostEqual(r["score"],1/(1+math.exp(-r["baseline"]-sum(r["contributions"].values()))))

    def test_split(self):
        for kind in ("ecg","eeg"):
            report = self.client.get(f"/api/{kind}/model").json["report"]
            self.assertTrue(set(report["train_subjects"]).isdisjoint(report["test_subjects"]))
            self.assertEqual(sum(r["n"] for r in report["groups"].values()),report["overall"]["n"])

    def test_metadata_and_shape(self):
        for kind in ("ecg","eeg"):
            data = self.payload(kind)
            for bad in (dict(channels=["wrong"]),dict(hz=100),dict(unit="V"),dict(samples=[[0]]),
                        dict(samples=[["?"]*len(row) for row in data["samples"]]),
                        dict(samples=[[0]*len(row) for row in data["samples"]])):
                r = self.client.post(f"/api/{kind}/predict",json={**data,**bad}).json
                self.assertEqual(r["status"],"unsupported")
                self.assertNotIn("score",r)

    def test_emergency(self):
        for kind in ("ecg","eeg"):
            r = self.client.post(f"/api/{kind}/predict",json={"chest_pain":True}).json
            self.assertEqual(r["status"],"emergency")

    def test_pages(self):
        for kind in ("ecg","eeg"):
            self.assertIn('<canvas',self.client.get("/"+kind).text)
            self.assertIn('href="/'+kind+'"',self.client.get("/").text)

    def test_extra_fields(self):
        data = self.payload("eeg")
        self.assertEqual(self.client.post("/api/eeg/predict",json=dict(data,patient="x")).status_code,400)
