"""Regression tests for face template handling and security gates."""

import pickle
import unittest
from unittest.mock import patch

import numpy as np

from config import FACE_THRESHOLD, SNAPSHOT_GATE_THRESHOLD
from modules import face_module as face
from modules.fusion import make_decision
from services import scoring_service


def _vector(seed: int, dimension: int = face.ARCFACE_EMBEDDING_SIZE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=dimension).astype(np.float32)
    return vector / np.linalg.norm(vector)


def _template(*embeddings: np.ndarray) -> bytes:
    return pickle.dumps(list(embeddings))


class FaceTemplateTests(unittest.TestCase):
    def test_legacy_pickled_template_still_loads(self):
        stored = _vector(1)

        embeddings, engine, independent = face._unpack_template(_template(stored))

        self.assertEqual(engine, face.ENGINE_ARCFACE)
        self.assertFalse(independent)
        self.assertEqual(len(embeddings), 1)

    def test_crafted_pickle_is_rejected(self):
        payload = pickle.dumps(eval)

        self.assertEqual(face._unpack_template(payload), ([], None, False))

    def test_best_match_hides_raw_aadhaar_and_matches_formatted_claim(self):
        stored = _vector(1)
        voter = {
            "voter_id": 7,
            "name": "Test Voter",
            "aadhaar_number": "123456789012",
            "face_encoding": _template(stored),
            "has_voted": False,
        }

        match = face._best_face_match(
            [stored],
            face.ENGINE_ARCFACE,
            [voter],
            threshold=0.0,
            claimed_aadhaar="1234 5678 9012",
        )

        self.assertIsNotNone(match)
        self.assertEqual(match["score"], 100.0)
        self.assertNotIn("raw_aadhaar", match)
        self.assertEqual(match["aadhaar_number"], "XXXX-XXXX-9012")
        self.assertTrue(match["matches_claimed"])

    def test_best_match_refuses_cross_engine_comparison(self):
        stored = _vector(1)
        voter = {
            "name": "ArcFace Voter",
            "aadhaar_number": "123456789012",
            "face_encoding": _template(stored),
        }
        haar_probe = np.ones(face.HAAR_EMBEDDING_SIZE, dtype=np.float32)

        match = face._best_face_match(
            [haar_probe],
            face.ENGINE_HAAR,
            [voter],
            threshold=0.0,
        )

        self.assertIsNone(match)

    def test_best_match_can_still_cover_legacy_haar_voters(self):
        stored = np.ones(face.HAAR_EMBEDDING_SIZE, dtype=np.float32)
        stored = stored / np.linalg.norm(stored)
        voter = {
            "name": "Legacy Voter",
            "aadhaar_number": "123456789012",
            "face_encoding": _template(stored),
        }

        match = face._best_face_match(
            {face.ENGINE_HAAR: [stored]},
            voters=[voter],
            threshold=0.0,
        )

        self.assertIsNotNone(match)
        self.assertEqual(match["score"], 100.0)

    def test_snapshot_gate_is_skipped_when_snapshot_is_not_independent(self):
        first, second = _vector(1), _vector(2)

        passed, score = face._snapshot_gate(
            first,
            second,
            face.ENGINE_ARCFACE,
            face.ENGINE_ARCFACE,
            independent=False,
        )

        self.assertTrue(passed)
        self.assertIsNone(score)

    def test_snapshot_gate_is_clamped_to_the_face_threshold(self):
        # cos(0.38) calibrates to ~63.3%: above FACE_THRESHOLD, below the
        # configured 65% snapshot threshold. The gate must not reject it.
        similarity = 0.38
        first = np.zeros(face.ARCFACE_EMBEDDING_SIZE, dtype=np.float32)
        second = np.zeros(face.ARCFACE_EMBEDDING_SIZE, dtype=np.float32)
        first[0] = 1.0
        second[0] = similarity
        second[1] = np.sqrt(1.0 - similarity**2)

        score = face._calibrate_face_score(similarity)
        self.assertGreaterEqual(score, FACE_THRESHOLD)
        self.assertLess(score, SNAPSHOT_GATE_THRESHOLD)

        passed, snapshot_score = face._snapshot_gate(
            first,
            second,
            face.ENGINE_ARCFACE,
            face.ENGINE_ARCFACE,
            independent=True,
        )

        self.assertTrue(passed)
        self.assertAlmostEqual(snapshot_score, score, places=2)


class FaceCaptureTests(unittest.TestCase):
    def test_capture_uses_real_frames_without_synthetic_samples(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        embedding = _vector(3)
        analysis = (embedding, np.array([10, 10, 100, 100]), face.ENGINE_ARCFACE)

        with patch.object(face, "_load_face_frame", return_value=frame), patch.object(
            face, "_analyze_face", return_value=analysis
        ), patch.object(face, "_save_verification_crop"):
            template, snapshot = face._capture_from_image_input(
                "Test Voter", ["frame-1", "frame-2"]
            )

        self.assertIsNotNone(template)
        self.assertIsNotNone(snapshot)
        self.assertEqual(len(pickle.loads(template)), 2)
        self.assertTrue(pickle.loads(snapshot)["independent"])

    def test_single_frame_capture_marks_snapshot_non_independent(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        embedding = _vector(4)
        analysis = (embedding, np.array([10, 10, 100, 100]), face.ENGINE_ARCFACE)

        with patch.object(face, "_load_face_frame", return_value=frame), patch.object(
            face, "_analyze_face", return_value=analysis
        ), patch.object(face, "_save_verification_crop"):
            template, snapshot = face._capture_from_image_input("Test Voter", "frame")

        self.assertEqual(len(pickle.loads(template)), 1)
        self.assertFalse(pickle.loads(snapshot)["independent"])

    def test_capture_rejects_multiple_identities(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        first = _vector(5)
        second = np.zeros(face.ARCFACE_EMBEDDING_SIZE, dtype=np.float32)
        second[0] = 1.0
        analyses = [
            (first, np.array([10, 10, 100, 100]), face.ENGINE_ARCFACE),
            (second, np.array([10, 10, 100, 100]), face.ENGINE_ARCFACE),
        ]

        with patch.object(face, "_load_face_frame", return_value=frame), patch.object(
            face, "_analyze_face", side_effect=analyses
        ), patch.object(face, "_save_verification_crop"):
            result = face._capture_from_image_input("Test Voter", ["a", "b"])

        self.assertIsNone(result)


class FaceQualityTests(unittest.TestCase):
    def test_blurry_capture_is_rejected(self):
        frame = np.full((200, 200, 3), 128, dtype=np.uint8)

        problem = face._quality_problem(frame, (50, 50, 150, 150), strict=True)

        self.assertIsNotNone(problem)
        self.assertIn("blurry", problem)

    def test_small_face_is_rejected(self):
        frame = np.full((200, 200, 3), 128, dtype=np.uint8)

        problem = face._quality_problem(frame, (10, 10, 40, 40), strict=True)

        self.assertIsNotNone(problem)
        self.assertIn("too small", problem)


class FaceLivenessTests(unittest.TestCase):
    def test_liveness_fails_closed_without_enough_frames(self):
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(5)]

        passed, variance = face._check_liveness(frames, num_frames=10)

        self.assertFalse(passed)
        self.assertEqual(variance, 0.0)

    def test_static_frames_fail_liveness(self):
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(10)]
        static_box = [(10, 10, 50, 50)]

        with patch.object(face, "_detect_face_boxes", return_value=static_box):
            passed, _ = face._check_liveness(frames, num_frames=10)

        self.assertFalse(passed)

    def test_moving_frames_pass_liveness(self):
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(10)]
        boxes = [[(10 + index, 10, 50 + index, 50)] for index in range(10)]

        with patch.object(face, "_detect_face_boxes", side_effect=boxes):
            passed, variance = face._check_liveness(frames, num_frames=10)

        self.assertTrue(passed)
        self.assertGreater(variance, 0.0)


class FaceComparisonTests(unittest.TestCase):
    def test_compare_faces_refuses_cross_engine_probe(self):
        stored = _vector(6)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        haar_embedding = np.ones(face.HAAR_EMBEDDING_SIZE, dtype=np.float32)

        with patch.object(face, "_load_face_frame", return_value=frame), patch.object(
            face,
            "_analyze_face",
            return_value=(haar_embedding, np.array([10, 10, 100, 100]), face.ENGINE_HAAR),
        ):
            authenticated, score = face.compare_faces(
                _template(stored), image_input="frame"
            )

        self.assertFalse(authenticated)
        self.assertEqual(score, 0.0)

    def test_same_engine_match_passes_and_remembers_embedding(self):
        stored = _vector(7)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)

        with patch.object(face, "_load_face_frame", return_value=frame), patch.object(
            face,
            "_analyze_face",
            return_value=(stored, np.array([10, 10, 100, 100]), face.ENGINE_ARCFACE),
        ):
            authenticated, score = face.compare_faces(
                _template(stored), image_input="frame"
            )

        self.assertTrue(authenticated)
        self.assertEqual(score, 100.0)
        self.assertIsNotNone(face.get_last_verified_face_embedding())

    def test_legacy_haar_template_forces_a_haar_probe(self):
        stored = np.ones(face.HAAR_EMBEDDING_SIZE, dtype=np.float32)
        stored = stored / np.linalg.norm(stored)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)

        with patch.object(face, "_load_face_frame", return_value=frame), patch.object(
            face,
            "_analyze_face",
            return_value=(stored, np.array([10, 10, 100, 100]), face.ENGINE_HAAR),
        ) as analyze:
            authenticated, score = face.compare_faces(
                _template(stored), image_input="frame"
            )

        self.assertTrue(authenticated)
        self.assertEqual(score, 100.0)
        self.assertEqual(analyze.call_args.kwargs["engine"], face.ENGINE_HAAR)


class FacePayloadTests(unittest.TestCase):
    def test_scoring_payload_strips_server_only_aadhaar(self):
        payload = scoring_service._register_payload(
            "face",
            match_factory=lambda: {
                "name": "Existing Voter",
                "aadhaar_number": "XXXX-XXXX-9012",
                "raw_aadhaar": "123456789012",
                "score": 99.0,
            },
            threshold=65.0,
            has_templates=True,
        )

        self.assertFalse(payload["passed"])
        self.assertEqual(payload["duplicate"]["name"], "Existing Voter")
        self.assertNotIn("raw_aadhaar", payload["duplicate"])

    def test_fusion_respects_security_gate_failure(self):
        authenticated, _, _, reason = make_decision(
            90.0,
            90.0,
            90.0,
            ml_prediction=True,
            ml_confidence=0.95,
            face_passed=False,
        )

        self.assertFalse(authenticated)
        self.assertIn("Face security gate failed", reason)


if __name__ == "__main__":
    unittest.main()
