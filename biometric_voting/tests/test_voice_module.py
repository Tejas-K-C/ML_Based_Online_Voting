"""Regression tests for speaker verification and voice template handling."""

import io
import pickle
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from config import VOICE_THRESHOLD
from modules import voice_module as voice


def _speech(
    f0: float = 120.0,
    f1: float = 500.0,
    f2: float = 1500.0,
    f3: float = 2500.0,
    seconds: float = 2.0,
    sample_rate: int = 16000,
) -> bytes:
    time = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    signal = (
        np.sin(2 * np.pi * f1 * time) * 0.5
        + np.sin(2 * np.pi * f2 * time) * 0.3
        + np.sin(2 * np.pi * f3 * time) * 0.2
    )
    signal = (signal * (1 + 0.4 * np.sin(2 * np.pi * (f0 / 30.0) * time))) * 0.4
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, (signal * 32767).astype(np.int16))
    return buffer.getvalue()


def _browser_style_speech(
    amplitude: float = 0.15, seconds: float = 3.0, sample_rate: int = 48000
) -> bytes:
    """Mimics a browser recording: 48 kHz PCM dominated by low formants.

    Pre-emphasis attenuates this signal heavily, so it catches silence gates
    that accidentally measure the pre-emphasised signal instead of the raw one.
    """
    time = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    signal = (
        np.sin(2 * np.pi * 520 * time) * 0.6
        + np.sin(2 * np.pi * 1200 * time) * 0.3
        + np.sin(2 * np.pi * 2400 * time) * 0.1
    )
    signal *= 1 + 0.35 * np.sin(2 * np.pi * 4 * time)
    signal = signal / np.max(np.abs(signal)) * amplitude
    pcm = (np.clip(signal, -1, 1) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, pcm)
    return buffer.getvalue()


class VoiceVerificationTests(unittest.TestCase):
    def setUp(self):
        self.encoder = patch.object(
            voice,
            "_encode_ecapa_audio",
            return_value=np.eye(voice.ECAPA_EMBEDDING_DIM, dtype=np.float32)[0],
        )
        self.encoder.start()
        self.addCleanup(self.encoder.stop)

    def test_moderate_48khz_recording_enrols(self):
        """A normal browser recording must not be mistaken for silence."""
        self.assertIsNotNone(
            voice.enroll_voice(_browser_style_speech(amplitude=0.15))
        )

    def test_quiet_but_audible_recording_enrols(self):
        self.assertIsNotNone(
            voice.enroll_voice(_browser_style_speech(amplitude=0.04))
        )

    def test_very_quiet_browser_recording_enrols(self):
        self.assertIsNotNone(
            voice.enroll_voice(_browser_style_speech(amplitude=0.003))
        )

    def test_enrollment_diagnostics_report_audio_measurements(self):
        diagnostics = {}

        self.assertIsNotNone(
            voice.enroll_voice(
                _browser_style_speech(amplitude=0.04), diagnostics=diagnostics
            )
        )
        self.assertEqual(diagnostics["sample_rate"], 48000)
        self.assertEqual(diagnostics["channels"], 1)
        self.assertEqual(diagnostics["duration_seconds"], 3.0)
        self.assertGreater(diagnostics["rms"], 0.001)
        self.assertGreater(diagnostics["peak"], diagnostics["rms"])

    def test_enrollment_diagnostics_explain_quiet_audio(self):
        diagnostics = {}

        self.assertIsNone(
            voice.enroll_voice(
                _browser_style_speech(amplitude=0.0005), diagnostics=diagnostics
            )
        )
        self.assertIn("too low", diagnostics["reason"])
        self.assertIn("RMS", diagnostics["reason"])

    def test_empty_recording_fails_closed(self):
        empty = io.BytesIO()
        wavfile.write(empty, 48000, np.zeros(0, dtype=np.int16))

        diagnostics = {}
        self.assertIsNone(voice.enroll_voice(empty.getvalue(), diagnostics))
        self.assertEqual(diagnostics["sample_rate"], 48000)
        self.assertEqual(diagnostics["samples"], 0)
        self.assertIn("no audio samples", diagnostics["reason"])

    def test_genuine_speaker_passes(self):
        enrolled_embedding = np.zeros(voice.ECAPA_EMBEDDING_DIM, dtype=np.float32)
        enrolled_embedding[0] = 1.0
        matching_embedding = np.zeros_like(enrolled_embedding)
        matching_embedding[0] = 0.8
        matching_embedding[1] = 0.6

        with patch.object(
            voice,
            "_encode_ecapa_audio",
            side_effect=[enrolled_embedding, matching_embedding],
        ):
            enrolled = voice.enroll_voice(_speech(130, 520, 1550))
            authenticated, score = voice.verify_voice(
                enrolled, _speech(132, 525, 1545)
            )

        self.assertTrue(authenticated)
        self.assertGreaterEqual(score, VOICE_THRESHOLD)

    def test_imposter_is_rejected(self):
        enrolled_embedding = np.zeros(voice.ECAPA_EMBEDDING_DIM, dtype=np.float32)
        enrolled_embedding[0] = 1.0
        imposter_embedding = np.zeros_like(enrolled_embedding)
        imposter_embedding[1] = 1.0

        with patch.object(
            voice,
            "_encode_ecapa_audio",
            side_effect=[enrolled_embedding, imposter_embedding],
        ):
            enrolled = voice.enroll_voice(_speech(110, 480, 1400))
            authenticated, score = voice.verify_voice(
                enrolled, _speech(240, 850, 2400)
            )

        self.assertFalse(authenticated)
        self.assertLess(score, VOICE_THRESHOLD)

    def test_short_clip_is_rejected(self):
        enrolled = voice.enroll_voice(_speech(130, 520, 1550))

        self.assertEqual(
            voice.verify_voice(enrolled, _speech(132, 525, 1545, seconds=0.3)),
            (False, 0.0),
        )

    def test_silent_clip_is_rejected(self):
        enrolled = voice.enroll_voice(_speech(130, 520, 1550))
        silence = io.BytesIO()
        wavfile.write(silence, 16000, np.zeros(16000 * 2, dtype=np.int16))

        self.assertEqual(
            voice.verify_voice(enrolled, silence.getvalue()), (False, 0.0)
        )

    def test_missing_template_is_not_gated(self):
        self.assertEqual(voice.verify_voice(None, b""), (True, None))

    def test_existing_handcrafted_template_uses_legacy_fallback(self):
        enrolled = pickle.dumps(np.ones(voice.EMBEDDING_DIM, dtype=np.float32))
        with patch.object(
            voice,
            "extract_legacy_voice_features_from_wav_bytes",
            return_value=np.ones(voice.EMBEDDING_DIM, dtype=np.float32),
        ) as legacy_extractor:
            authenticated, score = voice.verify_voice(enrolled, _speech())

        self.assertTrue(authenticated)
        self.assertGreaterEqual(score, VOICE_THRESHOLD)
        legacy_extractor.assert_called_once()

    def test_new_voice_can_be_checked_against_legacy_templates(self):
        voters = [
            {
                "voter_id": 7,
                "name": "Legacy Voter",
                "aadhaar_number": "123456789012",
                "voice_encoding": pickle.dumps(
                    np.ones(voice.EMBEDDING_DIM, dtype=np.float32)
                ),
            }
        ]
        with patch.object(
            voice,
            "extract_legacy_voice_features_from_wav_bytes",
            return_value=np.ones(voice.EMBEDDING_DIM, dtype=np.float32),
        ) as legacy_extractor:
            match = voice._best_voice_match(
                _speech(), voters, threshold=VOICE_THRESHOLD
            )

        self.assertEqual(match["voter_id"], 7)
        legacy_extractor.assert_called_once()

    def test_browser_audio_is_resampled_to_16khz_for_ecapa(self):
        with patch.object(
            voice, "_encode_ecapa_audio", return_value=np.ones(voice.ECAPA_EMBEDDING_DIM)
        ) as encoder:
            voice.enroll_voice(_browser_style_speech())

        self.assertEqual(encoder.call_args.args[0].size, 16000 * 3)

    def test_ecapa_failure_is_reported_as_model_unavailable(self):
        with patch.object(voice, "_encode_ecapa_audio", side_effect=RuntimeError("offline")):
            with self.assertRaises(voice.VoiceModelUnavailable):
                voice.enroll_voice(_speech())

    def test_ecapa_template_is_engine_tagged(self):
        with patch.object(
            voice, "_encode_ecapa_audio", return_value=np.ones(voice.ECAPA_EMBEDDING_DIM)
        ):
            template = voice.enroll_voice(_speech())

        decoded = voice.deserialize_voice_features(template)
        self.assertEqual(decoded["engine"], voice.ECAPA_ENGINE)
        self.assertEqual(decoded["embedding"].size, voice.ECAPA_EMBEDDING_DIM)


class VoiceTemplateSecurityTests(unittest.TestCase):
    def setUp(self):
        self.encoder = patch.object(
            voice,
            "_encode_ecapa_audio",
            return_value=np.eye(voice.ECAPA_EMBEDDING_DIM, dtype=np.float32)[0],
        )
        self.encoder.start()
        self.addCleanup(self.encoder.stop)

    def test_corrupt_template_fails_closed(self):
        self.assertEqual(
            voice.verify_voice(pickle.dumps(eval), _speech()), (False, 0.0)
        )

    def test_unknown_dimension_fails_closed(self):
        template = pickle.dumps(np.ones(7, dtype=np.float32))

        self.assertIsNone(voice.deserialize_voice_features(template))
        self.assertEqual(voice.verify_voice(template, _speech()), (False, 0.0))

    def test_dimension_mismatch_scores_zero(self):
        self.assertEqual(
            voice.calculate_voice_similarity(np.ones(44), np.ones(7)), 0.0
        )

    def test_legacy_71d_template_upgrades(self):
        legacy = pickle.dumps(np.random.default_rng(3).random(71).astype(np.float32))

        cleaned = voice.deserialize_voice_features(legacy)

        self.assertIsNotNone(cleaned)
        self.assertEqual(cleaned.size, voice.EMBEDDING_DIM)

    def test_match_payload_masks_aadhaar_and_flags_claimant(self):
        enrolled = voice.enroll_voice(_speech(130, 520, 1550))
        match = voice._best_voice_match(
            voice._get_voice_feat_from_input(enrolled),
            [
                {
                    "voter_id": 4,
                    "name": "Voice Voter",
                    "aadhaar_number": "123456789012",
                    "voice_encoding": enrolled,
                    "has_voted": False,
                }
            ],
            threshold=0.0,
            claimed_aadhaar="1234 5678 9012",
        )

        self.assertIsNotNone(match)
        self.assertNotIn("raw_aadhaar", match)
        self.assertEqual(match["aadhaar_number"], "XXXX-XXXX-9012")
        self.assertTrue(match["matches_claimed"])

    def test_corrupt_row_is_skipped_during_scan(self):
        enrolled = voice.enroll_voice(_speech(130, 520, 1550))
        voters = [
            {
                "voter_id": 1,
                "name": "Broken Voter",
                "aadhaar_number": "111111111111",
                "voice_encoding": pickle.dumps(eval),
                "has_voted": False,
            },
            {
                "voter_id": 2,
                "name": "Voice Voter",
                "aadhaar_number": "222222222222",
                "voice_encoding": enrolled,
                "has_voted": False,
            },
        ]

        match = voice._best_voice_match(
            voice._get_voice_feat_from_input(enrolled), voters, threshold=0.0
        )

        self.assertIsNotNone(match)
        self.assertEqual(match["voter_id"], 2)


if __name__ == "__main__":
    unittest.main()
