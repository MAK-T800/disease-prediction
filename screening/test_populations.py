import io
import json
import math
import unittest
from PIL import Image
import numpy as np
from server import app
from stages import STAGES
import mri


class StageTests(unittest.TestCase):
    client=app.test_client()

    def send(self,key,**changes):
        record=dict(STAGES[key].SAMPLE,chest_pain=False,stroke_signs=False)
        return self.client.post(f"/api/{key}/predict",json={**record,**changes}).json

    def test_forms_and_scores(self):
        for key,task in STAGES.items():
            page=self.client.get("/"+key).text
            for k in task.SAMPLE:
                self.assertIn(f'name="{k}"',page)
            result=self.send(key)
            logit=result["baseline"]+sum(result["contributions"].values())
            self.assertAlmostEqual(result["score"],1/(1+math.exp(-logit)))

    def test_age_bounds(self):
        for key,lo,hi in [("pediatric",5,11),("maternal",18,45),("geriatric",65,79)]:
            for age in (lo,hi):
                self.assertIn("score",self.send(key,age=age))
            for age in (lo-1,hi+1,lo+.5,False):
                self.assertEqual(self.send(key,age=age)["status"],"unsupported")

    def test_pregnancy(self):
        for value in [None,0,True]:
            self.assertNotIn("score",self.send("maternal",pregnant=value))
        self.assertNotIn("score",self.send("maternal",systolic=80,diastolic=90))

    def test_stages_emergency(self):
        for key in STAGES:
            self.assertEqual(self.send(key,stroke_signs=True,age=0)["status"],"emergency")


class MriTests(unittest.TestCase):
    client=app.test_client()

    def post(self,**fields):
        return self.client.post("/api/mri/predict",json={**dict(chest_pain=False,stroke_signs=False,modality="axial-flair"),**fields}).json

    def test_groups(self):
        a,b,c=map(set,self.client.get("/api/mri/model").json["groups"])
        self.assertTrue(a.isdisjoint(b) and b.isdisjoint(c) and c.isdisjoint(a))
        self.assertEqual(len(a|b|c),110)

    def test_examples(self):
        self.assertIn('Download binary mask',self.client.get("/mri").text)
        for i in range(3):
            with self.client.get(f"/api/mri/image/{i}") as r:
                x=np.asarray(Image.open(io.BytesIO(r.data)))
            with self.client.get(f"/api/mri-ref/image/{i}") as r:
                ref=np.asarray(Image.open(io.BytesIO(r.data)))
            self.assertEqual(x.shape,(80,80))
            self.assertEqual(bool(ref.any()),i!=0)
            result=self.post(pixels=x.ravel().tolist())
            self.assertEqual(len(result["mask"]),6400)
            self.assertTrue(set(result["mask"])<={0,1})
            self.assertEqual(result["area"],sum(result["mask"]))
            self.assertTrue(0<=result["score"]<=1)

    def test_rejection(self):
        for pixels in ([256]*6400, [0]*6400, [False]*6400, [0,2],None):
            self.assertNotIn("mask",self.post(pixels=pixels))
        self.assertNotIn("mask",self.post(pixels=[1,255]*3200,modality="CT"))
        self.assertEqual(self.post(chest_pain=True)["status"],"emergency")
