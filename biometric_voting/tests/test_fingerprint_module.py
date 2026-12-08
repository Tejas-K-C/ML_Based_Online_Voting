"""Regression tests for fingerprint template handling and matching gates."""

import pickle
import unittest

import cv2
import numpy as np

from config import FINGERPRINT_THRESHOLD
from modules import fingerprint_module as fp

SAMPLE = "static/fingerprints/sample_fp_1.png"
OTHER = "static/fingerprints/sample_fp_2.png"


def _blank() -> np.ndarray:
    return np.full((320, 320), 240, dtype=np.uint8)


def _noise(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(128, 60, (320, 320)), 0, 255).astype(np.uint8)


class FingerprintEnrolmentTests(unittest.TestCase):
    def test_blank_scan_is_rejected(self):
        self.assertIsNone(fp.enroll_fingerprint(_blank()))

    def test_noise_scan_is_rejected(self):
        self.assertIsNone(fp.enroll_fingerprint(_noise()))

    def test_real_scan_enrols_with_engine_tag(self):
        template = fp.enroll_fingerprint(SAMPLE)

        self.assertIsNotNone(template)
        stored = pickle.loads(template)
        self.assertEqual(stored["engine"], fp.ENGINE_SIFT)
        self.assertEqual(stored["version"], 2)
        self.assertGreaterEqual(len(stored["descriptors"]), fp.FINGERPRINT_MIN_DESCRIPTORS)

    def test_undersized_scan_is_rejected(self):
        small = cv2.resize(cv2.imread(SAMPLE, cv2.IMREAD_GRAYSCALE), (60, 60))

        self.assertIsNone(fp.enroll_fingerprint(small))


class FingerprintMatchingTests(unittest.TestCase):
    def test_genuine_print_passes(self):
        template = fp.enroll_fingerprint(SAMPLE)

        authenticated, score = fp.verify_fingerprint(template, image_input=SAMPLE)

        self.assertTrue(authenticated)
        self.assertGreaterEqual(score, FINGERPRINT_THRESHOLD)

    def test_different_print_is_rejected(self):
        template = fp.enroll_fingerprint(SAMPLE)

        authenticated, _ = fp.verify_fingerprint(template, image_input=OTHER)

        self.assertFalse(authenticated)

    def test_geometric_noise_cannot_reach_the_gate(self):
        """Ten RANSAC inliers used to calibrate to ~54%, above the 50% gate."""
        stored = fp._load_template(fp.enroll_fingerprint(SAMPLE))
        live, _ = fp._get_template_from_input(OTHER)

        score, authenticated = fp._match_templates(stored, live)

        self.assertEqual(score, 0.0)
        self.assertFalse(authenticated)

    def test_second_scan_of_the_same_print_still_verifies(self):
        template = fp.enroll_fingerprint(SAMPLE)
        image = cv2.imread(SAMPLE, cv2.IMREAD_GRAYSCALE)
        height, width = image.shape
        rotated = cv2.warpAffine(
            image,
            cv2.getRotationMatrix2D((width / 2, height / 2), 2.5, 1.0),
            (width, height),
            borderValue=255,
        )

        authenticated, score = fp.verify_fingerprint(template, image_input=rotated)

        self.assertTrue(authenticated)
        self.assertGreaterEqual(score, FINGERPRINT_THRESHOLD)

    def test_cross_engine_comparison_fails_closed(self):
        stored = fp._load_template(fp.enroll_fingerprint(SAMPLE))
        image = cv2.imread(SAMPLE, cv2.IMREAD_GRAYSCALE)
        keypoints, descriptors = cv2.ORB_create(nfeatures=500).detectAndCompute(
            image, None
        )
        live = {
            "engine": fp.ENGINE_ORB,
            "descriptors": descriptors,
            "keypoints": fp._keypoint_tuples(keypoints),
            "shape": image.shape,
        }

        self.assertEqual(fp._match_templates(stored, live), (0.0, False))

    def test_legacy_template_without_engine_is_inferred(self):
        stored = pickle.loads(fp.enroll_fingerprint(SAMPLE))
        stored.pop("engine")

        self.assertEqual(fp._infer_engine(stored["descriptors"]), fp.ENGINE_SIFT)


class FingerprintSecurityTests(unittest.TestCase):
    def test_crafted_pickle_is_rejected(self):
        self.assertEqual(
            fp.verify_fingerprint(pickle.dumps(eval), image_input=SAMPLE),
            (False, 0.0),
        )

    def test_disabled_placeholder_fails_closed(self):
        placeholder = pickle.dumps({"disabled": True})

        self.assertEqual(
            fp.verify_fingerprint(placeholder, image_input=SAMPLE), (False, 0.0)
        )

    def test_owner_payload_masks_aadhaar_and_flags_claimant(self):
        match = fp._owner_info(
            {
                "voter_id": 1,
                "name": "Test Voter",
                "aadhaar_number": "123456789012",
                "has_voted": False,
            },
            88.4,
            claimed_aadhaar="1234 5678 9012",
        )

        self.assertNotIn("raw_aadhaar", match)
        self.assertEqual(match["aadhaar_number"], "XXXX-XXXX-9012")
        self.assertTrue(match["matches_claimed"])

    def test_claimed_aadhaar_is_excluded_from_duplicate_scan(self):
        template = fp.enroll_fingerprint(SAMPLE)
        voter = {
            "voter_id": 1,
            "name": "Test Voter",
            "aadhaar_number": "123456789012",
            "fingerprint_data": template,
            "has_voted": False,
        }

        match = fp._best_match(
            fp._load_template(template),
            [voter],
            threshold=0.0,
            exclude_aadhaar="1234 5678 9012",
        )

        self.assertIsNone(match)

    def test_dual_finger_enrollment_creates_bundle(self):
        bundle_bytes = fp.enroll_dual_fingerprints(SAMPLE, OTHER)
        self.assertIsNotNone(bundle_bytes)
        bundle = fp._load_template(bundle_bytes)
        self.assertTrue(bundle.get("multi_finger"))
        self.assertIn("thumb", bundle["fingers"])
        self.assertIn("index", bundle["fingers"])

    def test_dual_finger_verifies_with_either_thumb_or_index(self):
        bundle_bytes = fp.enroll_dual_fingerprints(SAMPLE, OTHER)
        # Verifying with Thumb (SAMPLE)
        auth_thumb, score_thumb = fp.verify_fingerprint(bundle_bytes, SAMPLE)
        self.assertTrue(auth_thumb)
        self.assertGreaterEqual(score_thumb, 70.0)

        # Verifying with Index (OTHER)
        auth_index, score_index = fp.verify_fingerprint(bundle_bytes, OTHER)
        self.assertTrue(auth_index)
        self.assertGreaterEqual(score_index, 70.0)

    def test_cross_finger_duplicate_detection(self):
        # Voter enrolled with dual fingers: Thumb=SAMPLE, Index=OTHER
        bundle_bytes = fp.enroll_dual_fingerprints(SAMPLE, OTHER)
        voter = {
            "voter_id": 1,
            "name": "Original Voter",
            "aadhaar_number": "1234 5678 9012",
            "fingerprint_data": bundle_bytes,
            "has_voted": False,
        }

        # Cheater tries to register with only Index (OTHER)
        index_live, _ = fp._get_template_from_input(OTHER)
        match = fp._best_match(index_live, [voter], threshold=55.0)
        self.assertIsNotNone(match)
        self.assertEqual(match["name"], "Original Voter")
        self.assertGreaterEqual(match["score"], 70.0)


if __name__ == "__main__":
    unittest.main()
