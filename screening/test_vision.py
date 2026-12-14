import io
import math
import unittest
import numpy as np
from PIL import Image
from server import app
from vision import xray,skin


class ImageTests(unittest.TestCase):
    client=app.test_client()

    def post(self,m,**fields):
        data=dict(chest_pain=False,stroke_signs=False,modality=m.modality)
        return self.client.post(f"/api/{m.kind}/predict",json={**data,**fields})

    def test_examples_and_activation(self):
        for m in (xray,skin):
            for label in m.examples:
                with self.client.get(f"/api/{m.kind}/image/{label}") as response:
                    pixels=np.asarray(Image.open(io.BytesIO(response.data))).ravel().tolist()
                r=self.post(m,pixels=pixels).json
                activation=np.array(r["activation"])
                self.assertEqual(activation.shape,(8,8))
                self.assertAlmostEqual(r["score"],1/(1+math.exp(-activation.mean()-r["bias"])),places=5)

    def test_invalid(self):
        for m,n in [(xray,4096),(skin,12288)]:
            for pixels in (None,[],[True]*n,[0]*n,[256]*n,[1.1]*n):
                r=self.post(m,pixels=pixels).json
                self.assertEqual(r["status"],"unsupported")
                self.assertNotIn("score",r)
            self.assertEqual(self.post(m,modality="phone photo").json["status"],"unsupported")
            self.assertEqual(self.post(m,patient="x").status_code,400)
        self.assertEqual(self.post(skin,pixels=[0,0,0,255,255,255]*2048).json["status"],"unsupported")

    def test_priority(self):
        for m in (xray,skin):
            self.assertEqual(self.post(m,stroke_signs=True).json["status"],"emergency")

    def test_image_routes(self):
        for m in (xray,skin):
            self.assertIn("Model view",self.client.get("/"+m.kind).text)
            self.assertEqual(self.client.get(f"/api/{m.kind}/image/123").status_code,404)
            r=self.client.get(f"/api/{m.kind}/model").json
            self.assertEqual(sum(z["n"] for z in r["by_label"].values()),r["test"])
            if m==skin:
                self.assertEqual(r["split"],"corrected lesion groups")
                self.assertNotIn("0",r["by_label"])
