import unittest

from server import app,MODULES
from catalogue import CATALOG


class DashboardTests(unittest.TestCase):
    client=app.test_client()

    def test_dashboard_links_and_pages(self):
        self.assertEqual(set(CATALOG),set(MODULES)|{"symptoms"})
        page=self.client.get("/").text
        for key in CATALOG:
            self.assertIn(f'href="/{key}"',page)
            self.assertIn('id="addCase"',self.client.get('/'+key).text)

    def test_symptom_bridge(self):
        self.assertEqual(self.client.get("/api/health").json["diseases_count"],66)
        r=self.client.post("/api/predict",json=dict(symptoms=["cough","high_fever"],text="")).json
        self.assertEqual(r["summary"]["key"],"symptoms")
        self.assertIn("cough",r["summary"]["tags"])
        self.assertNotIn("text",r["summary"])

    def test_pdf_roundtrip(self):
        data=dict(age=54,sex=1,bp=132,chol=220,chest_pain=False,stroke_signs=False)
        item=self.client.post("/api/cardiac/predict",json=data).json["summary"]
        self.assertEqual(item["profile"],dict(age=54,sex=1))
        self.assertNotIn("chol",item)
        payload=dict(id="MP-1234ABCD",age=54,sex=1,entries=[dict(item,example=False)])
        with self.client.post("/api/report.pdf",json=payload) as r:
            self.assertTrue(r.data.startswith(b"%PDF"))
            self.assertIn("MP-1234ABCD.pdf",r.headers["Content-Disposition"])
            self.assertEqual(r.headers["Cache-Control"],"no-store")

    def test_empty_and_invalid_export(self):
        for payload in [None,{},{"id":"MP-1234ABCD","entries":[]},{"id":"MP-1234ABCD","entries":[{}]}]:
            self.assertEqual(self.client.post("/api/report.pdf",json=payload).status_code,400)

    def test_no_score_receipt_on_excluded_input(self):
        for key in MODULES:
            r=self.client.post(f"/api/{key}/predict",json=dict(chest_pain=False,stroke_signs=False))
            self.assertFalse(r.json.get("summary"))
            self.assertNotIn("score",r.json)
