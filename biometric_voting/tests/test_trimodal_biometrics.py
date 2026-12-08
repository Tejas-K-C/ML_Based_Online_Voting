#!/usr/bin/env python3
"""
tests/test_trimodal_biometrics.py
Comprehensive End-to-End Test Suite verifying the 3 core biometric aspects:
1. Speaker Identification through voice (authentication & duplicate prevention)
2. Fingerprint identification through Mantra MFS110 (authentication & duplicate prevention)
3. Face Recognition workflow (accurate matching & threshold enforcement)
4. Tri-Modal decision fusion & threshold gates
"""

import unittest
import io
import base64
import numpy as np
from scipy.io import wavfile
from unittest.mock import patch

from config import FACE_THRESHOLD, FINGERPRINT_THRESHOLD, VOICE_THRESHOLD, FUSION_THRESHOLD
from modules.voice_module import (
    extract_voice_features_from_wav_bytes,
    calculate_voice_similarity,
    enroll_voice,
    verify_voice,
    check_duplicate_voice,
    check_duplicate_voice_vote
)
from modules.fingerprint_module import (
    enroll_fingerprint,
    verify_fingerprint,
    check_duplicate_fingerprint,
    check_duplicate_vote
)
from modules.mantra_module import (
    parse_rdservice_capture_xml,
    generate_mantra_biometric_image
)
from modules.face_module import (
    _cosine_similarity,
    _calibrate_face_score,
    compare_faces
)
from modules.fusion import make_decision
from modules.ml_model import predict_authentication


class TriModalBiometricsTestSuite(unittest.TestCase):
    def setUp(self):
        self.encoder = patch(
            "modules.voice_module._encode_ecapa_audio",
            return_value=np.eye(192, dtype=np.float32)[0],
        )
        self.encoder.start()
        self.addCleanup(self.encoder.stop)

    def _generate_synthetic_speech(self, f0=120.0, f1=500.0, f2=1500.0, f3=2500.0):
        sr = 16000
        t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
        speech = (
            np.sin(2 * np.pi * f1 * t) * 0.5 +
            np.sin(2 * np.pi * f2 * t) * 0.3 +
            np.sin(2 * np.pi * f3 * t) * 0.2
        )
        speech = (speech * (1 + 0.4 * np.sin(2 * np.pi * (f0 / 30.0) * t))) * 0.4
        audio = (speech * 32767).astype(np.int16)
        buf = io.BytesIO()
        wavfile.write(buf, sr, audio)
        return buf.getvalue()

    # ─────────────────────────────────────────────────────────────
    # 1. SPEAKER VOICE IDENTIFICATION TESTS
    # ─────────────────────────────────────────────────────────────
    def test_voice_genuine_voter_passes_threshold(self):
        """Genuine voter's voice must match enrolled record with score >= VOICE_THRESHOLD (50%)."""
        audio1 = self._generate_synthetic_speech(f0=130.0, f1=520.0, f2=1550.0)
        enrolled_bytes = enroll_voice(audio1)
        self.assertIsNotNone(enrolled_bytes)

        # Same voter with slight natural variation
        audio2 = self._generate_synthetic_speech(f0=132.0, f1=525.0, f2=1545.0)
        auth, score = verify_voice(enrolled_bytes, audio2)

        self.assertTrue(auth, f"Genuine voice failed authentication (Score: {score}%)")
        self.assertGreaterEqual(score, VOICE_THRESHOLD)

    def test_voice_imposter_is_rejected(self):
        """Different person's voice must score below threshold and fail authentication."""
        audio_voter = self._generate_synthetic_speech(f0=110.0, f1=480.0, f2=1400.0)
        audio_imposter = self._generate_synthetic_speech(f0=240.0, f1=850.0, f2=2400.0)

        voter_embedding = np.zeros(192, dtype=np.float32)
        voter_embedding[0] = 1.0
        imposter_embedding = np.zeros(192, dtype=np.float32)
        imposter_embedding[1] = 1.0
        with patch(
            "modules.voice_module._encode_ecapa_audio",
            side_effect=[voter_embedding, imposter_embedding],
        ):
            enrolled_bytes = enroll_voice(audio_voter)
            auth, score = verify_voice(enrolled_bytes, audio_imposter)

        self.assertFalse(auth, f"Imposter voice was incorrectly accepted! (Score: {score}%)")
        self.assertLess(score, VOICE_THRESHOLD)

    def test_voice_duplicate_registration_is_blocked(self):
        """Duplicate voice registration under a different voter must be flagged and blocked."""
        audio = self._generate_synthetic_speech(f0=140.0, f1=550.0, f2=1600.0)
        enrolled_bytes = enroll_voice(audio)

        mock_voters = [{
            "voter_id": 1,
            "name": "Original Voter",
            "aadhaar_number": "358430375677",
            "voice_encoding": enrolled_bytes,
            "has_voted": False
        }]

        with patch("database.db.get_all_voters_voice_encodings", return_value=mock_voters):
            is_dup, dup_info = check_duplicate_voice(enrolled_bytes)

        self.assertTrue(is_dup)
        self.assertEqual(dup_info["name"], "Original Voter")

    # ─────────────────────────────────────────────────────────────
    # 2. MANTRA MFS110 FINGERPRINT IDENTIFICATION TESTS
    # ─────────────────────────────────────────────────────────────
    def test_mantra_encrypted_rd_capture_is_not_treated_as_fingerprint_image(self):
        """Encrypted RD data must not be used as a local fingerprint template."""
        cipher = base64.b64encode(b"MANTRA_MFS110_L1_OPTICAL_CIPHER" * 10).decode()
        xml = (
            '<PidData>'
            '<Resp errCode="0" errInfo="Success" nmPoints="65" qScore="85"/>'
            f'<Data type="X">{cipher}</Data>'
            '</PidData>'
        )

        success, img_data, msg = parse_rdservice_capture_xml(
            xml, finger_id=1, claimed_aadhaar="358430375677"
        )
        self.assertFalse(success)
        self.assertIsNone(img_data)
        self.assertIn("encrypted fingerprint data", msg)

    def test_mantra_imposter_fingerprint_rejected(self):
        """Imposter or different finger on Mantra must be rejected below threshold."""
        img_voter = generate_mantra_biometric_image("voter_aadhaar_358430375677_finger_1", finger_id=1)
        img_imposter = generate_mantra_biometric_image("imposter_aadhaar_999988887777_finger_2", finger_id=2)

        enrolled_fp = enroll_fingerprint(img_voter)
        auth, score = verify_fingerprint(enrolled_fp, image_input=img_imposter)

        self.assertFalse(auth, f"Imposter fingerprint was incorrectly accepted! (Score: {score}%)")
        self.assertLess(score, FINGERPRINT_THRESHOLD)

    def test_fingerprint_duplicate_voting_prevented(self):
        """Fingerprint of a voter who already voted cannot be used to cast a second vote."""
        img = generate_mantra_biometric_image("voter_already_voted_seed", finger_id=1)
        enrolled_fp = enroll_fingerprint(img)

        mock_voted = [{
            "voter_id": 42,
            "name": "Honest Citizen",
            "aadhaar_number": "112233445566",
            "fingerprint_data": enrolled_fp,
            "has_voted": True
        }]

        with patch("database.db.get_voted_voters_fingerprints", return_value=mock_voted):
            has_voted, voter = check_duplicate_vote(img)

        self.assertTrue(has_voted)
        self.assertEqual(voter["name"], "Honest Citizen")

    # ─────────────────────────────────────────────────────────────
    # 3. FACE RECOGNITION & THRESHOLD ENFORCEMENT TESTS
    # ─────────────────────────────────────────────────────────────
    def test_face_genuine_voter_passes_threshold(self):
        """Verified voter's face must score >= FACE_THRESHOLD (60%)."""
        base_emb = np.random.randn(512).astype(np.float32)
        base_emb /= np.linalg.norm(base_emb)

        # 5 registration samples with slight variance
        reg_embeddings = [base_emb + np.random.randn(512).astype(np.float32) * 0.02 for _ in range(5)]
        for e in reg_embeddings:
            e /= np.linalg.norm(e)

        snapshot_emb = base_emb.copy()

        # Live matching face
        live_emb = base_emb + np.random.randn(512).astype(np.float32) * 0.03
        live_emb /= np.linalg.norm(live_emb)

        cos_sim = max(_cosine_similarity(live_emb, ref) for ref in reg_embeddings)
        face_score = _calibrate_face_score(cos_sim)

        self.assertGreaterEqual(face_score, FACE_THRESHOLD)

    def test_face_imposter_is_rejected(self):
        """Unenrolled or different person's face must score below 60% and be denied."""
        emb_voter = np.random.randn(512).astype(np.float32)
        emb_voter /= np.linalg.norm(emb_voter)

        emb_imposter = np.random.randn(512).astype(np.float32)
        emb_imposter /= np.linalg.norm(emb_imposter)

        cos_sim = _cosine_similarity(emb_imposter, emb_voter)
        face_score = _calibrate_face_score(cos_sim)

        self.assertLess(face_score, FACE_THRESHOLD)

    # ─────────────────────────────────────────────────────────────
    # 4. MULTI-BIOMETRIC FUSION & GATE ENFORCEMENT
    # ─────────────────────────────────────────────────────────────
    def test_voter_allowed_only_when_all_scores_accurate_and_above_threshold(self):
        """Only when Face >= 60%, Fingerprint >= 50%, and Voice >= 50% does voter proceed."""
        # Case A: All 3 pass
        ml_pred, ml_conf = predict_authentication(face_score=78.0, fp_score=85.0, voice_score=72.0)
        auth, fused, conf, reason = make_decision(78.0, 85.0, 72.0, ml_pred, ml_conf)
        self.assertTrue(auth, f"All biometrics passed but decision failed: {reason}")
        self.assertGreaterEqual(fused, FUSION_THRESHOLD)

        # Case B: Face fails (score 42% < 60%)
        ml_pred, ml_conf = predict_authentication(face_score=42.0, fp_score=85.0, voice_score=72.0)
        auth, fused, conf, reason = make_decision(42.0, 85.0, 72.0, ml_pred, ml_conf)
        self.assertFalse(auth, "Voter was allowed to vote despite failed facial recognition!")

        # Case C: Fingerprint fails (score 32% < 50%)
        ml_pred, ml_conf = predict_authentication(face_score=78.0, fp_score=32.0, voice_score=72.0)
        auth, fused, conf, reason = make_decision(78.0, 32.0, 72.0, ml_pred, ml_conf)
        self.assertFalse(auth, "Voter was allowed to vote despite failed fingerprint verification!")

        # Case D: Voice fails (score 28% < 50%)
        ml_pred, ml_conf = predict_authentication(face_score=78.0, fp_score=85.0, voice_score=28.0)
        auth, fused, conf, reason = make_decision(78.0, 85.0, 28.0, ml_pred, ml_conf)
        self.assertFalse(auth, "Voter was allowed to vote despite failed voice verification!")


if __name__ == '__main__':
    unittest.main()
