"""Unit tests for the tri-modal biometric evaluation service."""

import unittest
from unittest.mock import patch

from services.biometric_service import evaluate_biometrics

VOTER = {
    "voter_id": 1,
    "name": "Test Voter",
    "aadhaar_number": "234567890123",
    "face_encoding": b"face",
    "face_snapshot": b"snapshot",
    "fingerprint_data": b"fingerprint",
    "voice_encoding": b"voice",
}


class BiometricServiceTests(unittest.TestCase):
    @patch("services.biometric_service.verify_voice", return_value=(True, 72.0))
    @patch("services.biometric_service.detect_fingerprint_owner")
    @patch("services.biometric_service.compare_faces", return_value=(False, 40.0, None))
    def test_impersonation_stops_further_biometric_checks(self, _face, detect_owner, _voice):
        detect_owner.return_value = (
            True,
            {"name": "Real Owner", "aadhaar_number": "XXXX-XXXX-9999"},
        )

        with patch("services.biometric_service.verify_fingerprint") as verify_fp:
            result = evaluate_biometrics(
                VOTER,
                face_input="live-face",
                fingerprint_input="live-finger",
                voice_bytes=b"audio",
            )

        verify_fp.assert_not_called()
        self.assertTrue(result.impersonating)
        self.assertEqual(result.fp_score, 0.0)
        self.assertEqual(result.voice_score, 72.0)
        self.assertIn("Real Owner", result.reason)
        self.assertIn("XXXX-XXXX-9999", result.reason)

    @patch("services.biometric_service.check_duplicate_vote", return_value=(False, None))
    @patch("services.biometric_service.detect_fingerprint_owner", return_value=(False, None))
    @patch("services.biometric_service.verify_fingerprint", return_value=(True, 88.0))
    @patch("services.biometric_service.compare_faces", return_value=(True, 82.0, None))
    @patch("services.biometric_service.check_duplicate_face_vote", return_value=(False, None))
    @patch("services.biometric_service.verify_voice", return_value=(True, 75.0))
    @patch(
        "services.biometric_service.predict_authentication",
        return_value=(True, 0.95),
    )
    @patch(
        "services.biometric_service.make_decision",
        return_value=(True, 82.0, 0.95, "All checks passed"),
    )
    def test_legacy_voter_without_voice_template_keeps_voice_score_empty(
        self, _decision, _predict, _voice, _dup_face, _face, _fp, _owner, _dup_vote
    ):
        voter = dict(VOTER, voice_encoding=None)

        result = evaluate_biometrics(
            voter,
            face_input="live-face",
            fingerprint_input="live-finger",
            voice_bytes=None,
        )

        self.assertFalse(result.voice_required)
        self.assertIsNone(result.voice_score)
        self.assertTrue(result.passed)
        self.assertIsNone(result.scores_payload()["voice_score"])


if __name__ == "__main__":
    unittest.main()
