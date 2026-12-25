import json
import unittest

from fastapi.testclient import TestClient

from api.main import app
from api.model import ROOT


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = TestClient(app)
        cls.data = json.loads((ROOT / "src" / "research.json").read_text())
        cls.accounts = [dict(values=row) for row in cls.data["examples"]]

    def test_single(self):
        threshold = self.c.get("/api/schema").json()["threshold"]
        for a, expected in zip(self.accounts, self.data["expected"]):
            r = self.c.post("/api/predict", json=a)
            self.assertEqual(r.status_code, 200)
            self.assertAlmostEqual(r.json()["probability"], expected, places=9)
            self.assertEqual(r.json()["flagged"], expected >= threshold)

    def test_batch(self):
        r = self.c.post("/api/batch", json={"accounts": self.accounts * 125})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()), 1000)
        for result, expected in zip(r.json(), self.data["expected"] * 125):
            self.assertAlmostEqual(result["probability"], expected, places=9)

    def test_invalid(self):
        for payload in (
            {"values": []},
            {"values": [0] * 23},
            {"values": [10000.5] * 23},
            {**self.accounts[0], "customer_id": 11},
        ):
            self.assertEqual(self.c.post("/api/predict", json=payload).status_code, 422)
        for accounts in [[], self.accounts * 126]:
            self.assertEqual(
                self.c.post("/api/batch", json={"accounts": accounts}).status_code, 422
            )

    def test_frontend(self):
        r = self.c.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn('name="lens-api"', r.text)
        self.assertEqual(
            self.c.get(r.text.split('src="')[1].split('"')[0]).status_code, 200
        )
        self.assertEqual(self.c.get("/src/weights.json").status_code, 404)
