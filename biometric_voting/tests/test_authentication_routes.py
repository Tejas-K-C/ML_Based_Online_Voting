"""Route-level tests for authentication and voting behaviour."""

import unittest
from unittest.mock import patch

from app import create_app
from services.biometric_service import BiometricEvaluation

VOTER = {
    "voter_id": 7,
    "name": "Test Voter",
    "aadhaar_number": "234567890123",
    "email": "voter@example.com",
    "has_voted": False,
}


class AuthenticationRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(auto_init_db=False, auto_train_model=False)

    def setUp(self):
        self.client = self.app.test_client()

    def _post(self):
        return self.client.post(
            "/authenticate",
            data={"aadhaar": VOTER["aadhaar_number"], "fingerprint": "fp-data"},
        )

    @patch("routes.authentication.evaluate_biometrics")
    @patch("routes.authentication.get_voter_by_aadhaar", return_value=VOTER)
    @patch("routes.authentication.log_attempt")
    @patch("routes.authentication._send_confirmation")
    @patch("routes.authentication.OTP_AUTHENTICATION_ENABLED", False)
    def test_successful_authentication_returns_all_scores(
        self, _confirmation, log_attempt, _get_voter, evaluate
    ):
        evaluate.return_value = BiometricEvaluation(
            face_auth=True,
            face_score=82.0,
            fp_auth=True,
            fp_score=91.0,
            voice_auth=True,
            voice_score=74.0,
            authenticated=True,
            fused_score=82.5,
            ml_confidence=0.93,
        )

        response = self._post()
        payload = response.get_json()

        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["face_score"], 82.0)
        self.assertEqual(payload["fp_score"], 91.0)
        self.assertEqual(payload["voice_score"], 74.0)
        self.assertEqual(payload["fused_score"], 82.5)
        self.assertEqual(payload["redirect"], "/vote")
        log_attempt.assert_called_once()
        self.assertEqual(log_attempt.call_args.args[-1], "pass")

    @patch("routes.authentication.evaluate_biometrics")
    @patch("routes.authentication.get_voter_by_aadhaar", return_value=VOTER)
    @patch("routes.authentication.log_attempt")
    def test_duplicate_fingerprint_vote_is_blocked(
        self, log_attempt, _get_voter, evaluate
    ):
        evaluate.return_value = BiometricEvaluation(
            has_voted_fp=True,
            voted_voter_fp={
                "name": "Other Voter",
                "aadhaar_number": "XXXX-XXXX-9999",
            },
        )

        payload = self._post().get_json()

        self.assertEqual(payload["status"], "error")
        self.assertTrue(payload["is_duplicate_vote"])
        self.assertIn("Other Voter", payload["message"])
        self.assertEqual(log_attempt.call_args.args[-1], "fail")

    @patch("routes.authentication.evaluate_biometrics")
    @patch("routes.authentication.get_voter_by_aadhaar", return_value=VOTER)
    @patch("routes.authentication.log_attempt")
    def test_impersonating_fingerprint_is_blocked(
        self, log_attempt, _get_voter, evaluate
    ):
        evaluate.return_value = BiometricEvaluation(
            face_score=40.0,
            impersonating=True,
            reason=(
                "Biometric Security Alert: fingerprint belongs to voter "
                "'Real Owner' (XXXX-XXXX-9999)."
            ),
            fingerprint_owner={
                "name": "Real Owner",
                "aadhaar_number": "XXXX-XXXX-9999",
            },
        )

        payload = self._post().get_json()

        self.assertEqual(payload["status"], "error")
        self.assertIn("Real Owner", payload["message"])
        self.assertEqual(payload["face_score"], 40.0)
        self.assertEqual(payload["fp_score"], 0.0)
        self.assertIsNone(payload["voice_score"])
        self.assertEqual(log_attempt.call_args.args[-1], "fail")

    @patch("routes.authentication.evaluate_biometrics")
    @patch("routes.authentication.get_voter_by_aadhaar", return_value=VOTER)
    @patch("routes.authentication.log_attempt")
    def test_failed_biometrics_return_reason_and_scores(
        self, _log_attempt, _get_voter, evaluate
    ):
        evaluate.return_value = BiometricEvaluation(
            face_score=42.0,
            fp_score=90.0,
            voice_score=70.0,
            fused_score=61.0,
            failures=["Face Match (42.0% < 60%)"],
        )
        evaluate.return_value.reason = "Biometric Verification Failed: Face Match."

        payload = self._post().get_json()

        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["face_score"], 42.0)
        self.assertIn("Biometric Verification Failed", payload["message"])

    @patch("routes.authentication.evaluate_biometrics")
    @patch("routes.authentication.get_voter_by_aadhaar", return_value=VOTER)
    @patch("routes.authentication.log_attempt")
    @patch("routes.authentication.create_otp", return_value="123456")
    @patch(
        "routes.authentication.send_authentication_otp_email",
        return_value=(True, "sent"),
    )
    @patch("routes.authentication.OTP_AUTHENTICATION_ENABLED", True)
    def test_passing_biometrics_requests_2fa(
        self, _send_email, _create_otp, _log_attempt, _get_voter, evaluate
    ):
        evaluate.return_value = BiometricEvaluation(
            authenticated=True, fused_score=80.0, ml_confidence=0.9
        )

        payload = self._post().get_json()

        self.assertEqual(payload["status"], "otp_required")
        self.assertEqual(payload["aadhaar"], VOTER["aadhaar_number"])
        self.assertEqual(payload["email_sent"], True)

    @patch("routes.authentication.get_voter_by_aadhaar")
    def test_already_voted_voter_is_blocked_before_biometrics(self, get_voter):
        get_voter.return_value = dict(VOTER, has_voted=True)

        payload = self._post().get_json()

        self.assertEqual(payload["status"], "error")
        self.assertTrue(payload["is_duplicate_vote"])


class VotingRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(auto_init_db=False, auto_train_model=False)

    def setUp(self):
        self.client = self.app.test_client()

    def _login(self):
        with self.client.session_transaction() as session:
            session["voter_id"] = VOTER["voter_id"]
            session["voter_name"] = VOTER["name"]
            session["voter_email"] = VOTER["email"]

    @patch("routes.voting.send_voting_confirmation_email", return_value=(True, "ok"))
    @patch("routes.voting.mark_voted", return_value=(True, "Vote recorded."))
    @patch("routes.voting.get_voter_by_id", return_value=VOTER)
    def test_authenticated_voter_can_cast_a_vote(
        self, _get_voter, mark_voted, _send_email
    ):
        self._login()

        response = self.client.post(
            "/vote",
            data={"candidate": "Candidate A - Party X"},
        )
        payload = response.get_json()

        self.assertEqual(payload["status"], "success")
        mark_voted.assert_called_once_with(VOTER["voter_id"], "Candidate A - Party X")

    def test_duplicate_vote_response_clears_the_session(self):
        with patch(
            "routes.voting.get_voter_by_id", return_value=dict(VOTER, has_voted=True)
        ):
            self._login()
            response = self.client.post(
                "/vote", data={"candidate": "Candidate A - Party X"}
            )

        self.assertEqual(response.status_code, 302)
        with self.client.session_transaction() as session:
            self.assertNotIn("voter_id", session)

    @patch("routes.voting.get_voter_by_id", return_value=VOTER)
    def test_invalid_candidate_is_rejected(self, _get_voter):
        self._login()

        payload = self.client.post("/vote", data={"candidate": "Nobody"}).get_json()

        self.assertEqual(payload["status"], "error")


if __name__ == "__main__":
    unittest.main()
