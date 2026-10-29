"""Tests for the Flask application factory and blueprint wiring."""

import unittest
from unittest.mock import patch

from app import create_app


class AppFactoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Startup hooks are disabled so tests never touch MySQL or train a model.
        cls.app = create_app(auto_init_db=False, auto_train_model=False)
        cls.client = cls.app.test_client()

    def test_blueprint_endpoints_are_registered(self):
        endpoints = set(self.app.view_functions)
        self.assertIn("main.index", endpoints)
        self.assertIn("registration.register", endpoints)
        self.assertIn("authentication.authenticate", endpoints)
        self.assertIn("voting.vote", endpoints)
        self.assertIn("mobile.server_info", endpoints)
        self.assertIn("mantra.mantra_status", endpoints)
        self.assertIn("scoring.score_biometric", endpoints)
        self.assertIn(
            "registration.check_fingerprint_duplicate_route", endpoints
        )

    def test_public_pages_render_without_touching_the_database(self):
        for path in ("/", "/register", "/authenticate"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            self.assertIn(b"<!DOCTYPE html>", response.data)

    def test_authentication_pages_load_the_shared_capture_script(self):
        for path in ("/register", "/authenticate"):
            response = self.client.get(path)
            self.assertIn(b"static/capture.js", response.data, path)
            self.assertIn(b"static/biometric_score.js", response.data, path)

    def test_vote_requires_an_authenticated_session(self):
        response = self.client.get("/vote")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/authenticate", response.headers["Location"])

    @patch("routes.registration.check_fingerprint_duplicate")
    def test_legacy_fingerprint_duplicate_endpoint_is_available(self, check):
        check.return_value = (True, {"name": "Existing Voter"})

        response = self.client.post(
            "/api/check-fingerprint-duplicate", json={"image_data": "fp"}
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["is_duplicate"])
        self.assertEqual(payload["duplicate_info"]["name"], "Existing Voter")

    def test_shared_capture_script_is_served(self):
        with self.client.get("/static/capture.js") as response:
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"CameraCapture", response.data)

    def test_biometric_score_script_is_served(self):
        with self.client.get("/static/biometric_score.js") as response:
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"BiometricScorer", response.data)


if __name__ == "__main__":
    unittest.main()
