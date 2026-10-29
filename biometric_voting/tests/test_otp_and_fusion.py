"""Unit tests for OTP lifecycle handling and score-level fusion."""

import unittest

from modules.fusion import fuse_scores, make_decision
from modules.otp_manager import (
    clear_otp,
    create_otp,
    is_verified,
    mask_email,
    verify_otp,
)


class OtpManagerTests(unittest.TestCase):
    identifier = "otp-tests@example.com"

    def setUp(self):
        clear_otp(self.identifier, purpose="auth")
        clear_otp(self.identifier, purpose="register")

    def tearDown(self):
        clear_otp(self.identifier, purpose="auth")
        clear_otp(self.identifier, purpose="register")

    def test_created_otp_verifies_once(self):
        code = create_otp(self.identifier, purpose="auth", expiry_seconds=60)

        self.assertEqual(len(code), 6)
        self.assertTrue(code.isdigit())
        self.assertFalse(is_verified(self.identifier, purpose="auth"))

        self.assertTrue(verify_otp(self.identifier, code, purpose="auth")[0])
        self.assertTrue(is_verified(self.identifier, purpose="auth"))

    def test_wrong_otp_is_rejected_and_counts_down_attempts(self):
        create_otp(self.identifier, purpose="auth", expiry_seconds=60)

        success, message = verify_otp(
            self.identifier, "000000", purpose="auth", max_attempts=3
        )

        self.assertFalse(success)
        self.assertIn("2 attempt(s) remaining", message)

    def test_otp_is_invalidated_after_max_attempts(self):
        create_otp(self.identifier, purpose="auth", expiry_seconds=60)

        for _ in range(3):
            verify_otp(self.identifier, "000000", purpose="auth", max_attempts=3)

        success, message = verify_otp(
            self.identifier, "000000", purpose="auth", max_attempts=3
        )
        self.assertFalse(success)
        self.assertIn("Too many failed attempts", message)

    def test_expired_otp_is_rejected(self):
        code = create_otp(self.identifier, purpose="auth", expiry_seconds=-1)

        success, message = verify_otp(self.identifier, code, purpose="auth")

        self.assertFalse(success)
        self.assertIn("expired", message.lower())

    def test_clear_otp_removes_the_record(self):
        code = create_otp(self.identifier, purpose="register", expiry_seconds=60)
        clear_otp(self.identifier, purpose="register")

        success, _ = verify_otp(self.identifier, code, purpose="register")
        self.assertFalse(success)

    def test_mask_email_hides_the_local_part(self):
        self.assertEqual(mask_email("tejaskumar7519@gmail.com"), "te***19@gmail.com")
        self.assertEqual(mask_email("ab@example.com"), "a***@example.com")
        self.assertEqual(mask_email("not-an-email"), "not-an-email")


class FusionTests(unittest.TestCase):
    def test_only_supplied_modalities_contribute_to_the_fused_score(self):
        self.assertAlmostEqual(fuse_scores(80.0), 80.0)
        # Face (50%) and fingerprint (25%) renormalise to a 2:1 weighting.
        self.assertAlmostEqual(fuse_scores(90.0, 60.0), 80.0)

    def test_all_modalities_above_threshold_pass(self):
        authenticated, fused, confidence, reason = make_decision(
            78.0, 85.0, 72.0, ml_prediction=True, ml_confidence=0.9
        )

        self.assertTrue(authenticated)
        self.assertGreaterEqual(fused, 60.0)
        self.assertEqual(reason, "All checks passed")

    def test_a_failed_modality_blocks_authentication(self):
        authenticated, _, _, reason = make_decision(
            42.0, 85.0, 72.0, ml_prediction=True, ml_confidence=0.9
        )

        self.assertFalse(authenticated)
        self.assertIn("Face score", reason)

    def test_low_ml_confidence_for_an_imposter_blocks_authentication(self):
        authenticated, _, _, reason = make_decision(
            90.0, 90.0, 90.0, ml_prediction=False, ml_confidence=0.2
        )

        self.assertFalse(authenticated)
        self.assertIn("ML model classified as imposter", reason)


if __name__ == "__main__":
    unittest.main()
