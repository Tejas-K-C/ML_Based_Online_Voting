"""Tests for the live per-modality scoring endpoint."""

import io
import unittest
from unittest.mock import patch

from app import create_app

VOTER = {
    "voter_id": 7,
    "name": "Test Voter",
    "aadhaar_number": "234567890123",
    "email": "voter@example.com",
    "has_voted": False,
}


class ScoringRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(auto_init_db=False, auto_train_model=False)

    def setUp(self):
        self.client = self.app.test_client()

    def test_unknown_modality_is_rejected(self):
        response = self.client.post(
            "/api/biometric/score",
            data={"modality": "retina", "mode": "authenticate"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("Unknown biometric modality", response.get_json()["message"])

    def test_invalid_aadhaar_is_rejected_for_authentication(self):
        response = self.client.post(
            "/api/biometric/score",
            data={
                "modality": "face",
                "mode": "authenticate",
                "aadhaar": "12",
                "face_image_data": "data:image/jpeg;base64,abc",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("12-digit Aadhaar", response.get_json()["message"])

    @patch("routes.scoring.get_voter_by_aadhaar", return_value=None)
    def test_unknown_voter_is_rejected_for_authentication(self, _get_voter):
        response = self.client.post(
            "/api/biometric/score",
            data={
                "modality": "face",
                "mode": "authenticate",
                "aadhaar": VOTER["aadhaar_number"],
                "face_image_data": "data:image/jpeg;base64,abc",
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertIn("not found", response.get_json()["message"])

    def test_missing_face_capture_is_rejected(self):
        response = self.client.post(
            "/api/biometric/score",
            data={"modality": "face", "mode": "register"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")
        self.assertIn("Capture a face", response.get_json()["message"])

    @patch("services.scoring_service.compare_faces", return_value=(True, 83.44))
    @patch("routes.scoring.get_voter_by_aadhaar")
    def test_authenticate_face_returns_one_to_one_percentage(
        self, get_voter, _compare
    ):
        get_voter.return_value = dict(VOTER, face_encoding=b"stored")

        response = self.client.post(
            "/api/biometric/score",
            data={
                "modality": "face",
                "mode": "authenticate",
                "aadhaar": VOTER["aadhaar_number"],
                "face_image_data": "data:image/jpeg;base64,abc",
            },
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["score"], 83.4)
        self.assertEqual(payload["threshold"], 60.0)
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["comparison"], "1:1")

    @patch("services.scoring_service._has_face_templates", return_value=False)
    def test_register_face_with_no_templates_is_neutral(self, _has_templates):
        response = self.client.post(
            "/api/biometric/score",
            data={
                "modality": "face",
                "mode": "register",
                "aadhaar": VOTER["aadhaar_number"],
                "face_image_data": "data:image/jpeg;base64,abc",
            },
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(payload["score"])
        self.assertTrue(payload["passed"])
        self.assertIn("First enrolment", payload["message"])

    @patch("services.scoring_service._has_fingerprint_templates", return_value=True)
    @patch(
        "services.scoring_service.best_fingerprint_match",
        return_value={
            "name": "Existing Voter",
            "aadhaar_number": "XXXX-XXXX-9999",
            "score": 72.0,
        },
    )
    def test_register_fingerprint_flags_duplicate_above_gate(
        self, _best_match, _has_templates
    ):
        response = self.client.post(
            "/api/biometric/score",
            data={
                "modality": "fingerprint",
                "mode": "register",
                "aadhaar": VOTER["aadhaar_number"],
                "fingerprint_image_data": "fp-data",
            },
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["score"], 72.0)
        self.assertEqual(payload["threshold"], 55.0)
        self.assertFalse(payload["passed"])
        self.assertEqual(payload["comparison"], "1:N")
        self.assertEqual(payload["duplicate"]["name"], "Existing Voter")

    @patch("routes.scoring.get_voter_by_aadhaar")
    def test_authenticate_voice_without_template_is_not_gated(self, get_voter):
        get_voter.return_value = dict(VOTER)

        response = self.client.post(
            "/api/biometric/score",
            data={
                "modality": "voice",
                "mode": "authenticate",
                "aadhaar": VOTER["aadhaar_number"],
                "voice_audio": (io.BytesIO(b"RIFF0000WAVE"), "voice.wav"),
            },
            content_type="multipart/form-data",
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(payload["score"])
        self.assertTrue(payload["passed"])
        self.assertIn("no enrolled voiceprint", payload["message"])


if __name__ == "__main__":
    unittest.main()
