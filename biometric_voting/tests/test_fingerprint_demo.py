"""Tests for the isolated, non-enrolling fingerprint demonstrations."""

import io
import unittest
from unittest.mock import patch

from app import create_app


class FingerprintDemoRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(auto_init_db=False, auto_train_model=False)

    def setUp(self):
        self.client = self.app.test_client()

    def test_demo_page_is_available(self):
        response = self.client.get("/fingerprint-demo")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"does not enroll or authenticate voters", response.data)

    def test_same_sample_matches(self):
        response = self.client.post(
            "/api/demo/fingerprint-match",
            json={"scenario": "same"},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "success")
        self.assertTrue(payload["matched"])
        self.assertGreaterEqual(payload["score"], payload["threshold"])
        self.assertIn("does not use a live Mantra scan", payload["message"])

    def test_different_sample_does_not_match(self):
        response = self.client.post(
            "/api/demo/fingerprint-match",
            json={"scenario": "different"},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "success")
        self.assertFalse(payload["matched"])

    def test_unknown_demo_scenario_is_rejected(self):
        response = self.client.post(
            "/api/demo/fingerprint-match",
            json={"scenario": "uploaded-voter-image"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    @patch(
        "routes.mantra.discover_mantra_service",
        return_value=(True, 11100, "rd", "ready"),
    )
    @patch(
        "routes.mantra.urllib.request.urlopen",
        return_value=io.BytesIO(
            b"<PidData><Resp errCode='0' errInfo='Success' nmPoints='48' "
            b"qScore='85'/><Data type='X'>encrypted-demo-payload</Data></PidData>"
        ),
    )
    def test_live_rd_demo_reports_encrypted_scan_without_returning_payload(
        self, _urlopen, _discover
    ):
        response = self.client.post("/api/mantra/demo-capture")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["success"])
        self.assertFalse(payload["image_available"])
        self.assertNotIn("encrypted-demo-payload", response.get_data(as_text=True))
        self.assertIn("does not save or enroll", payload["message"])


if __name__ == "__main__":
    unittest.main()
