"""SpeechBrain ECAPA speaker verification with legacy-template fallback."""

from __future__ import annotations

import io
import os
import pickle
import threading
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.fft import dct, rfft, rfftfreq
from scipy.io import wavfile
from scipy.signal import resample_poly

from config import (
    VOICE_DIR,
    VOICE_DUPLICATE_THRESHOLD,
    VOICE_MIN_SECONDS,
    VOICE_MODEL_CACHE_DIR,
    VOICE_THRESHOLD,
)
from modules.common import (
    mask_aadhaar,
    matches_claimed,
    normalize_aadhaar,
    normalize_vector,
    safe_unpickle,
)

os.makedirs(VOICE_DIR, exist_ok=True)

ECAPA_SAMPLE_RATE = 16000
MIN_RMS_ENERGY = 0.001
LEGACY_MIN_RMS_ENERGY = 0.008
EMBEDDING_DIM = 44
LEGACY_EMBEDDING_DIM = 71
ECAPA_EMBEDDING_DIM = 192
ECAPA_ENGINE = "speechbrain_ecapa_tdnn"
LEGACY_ENGINE = "legacy_mfcc"
ECAPA_MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_MODEL_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
ECAPA_COSINE_THRESHOLD = 0.25
_ecapa_model = None
_ecapa_model_lock = threading.RLock()


# ─────────────────────────────────────────────────────────────
# Mel / MFCC helpers
# ─────────────────────────────────────────────────────────────


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _get_mel_filterbank(num_filters: int, n_fft: int, sample_rate: int) -> np.ndarray:
    """Creates a Mel-filterbank matrix of shape ``(num_filters, n_fft // 2 + 1)``."""
    low_freq_mel = _hz_to_mel(80)
    high_freq_mel = _hz_to_mel(sample_rate / 2)
    mel_points = np.linspace(low_freq_mel, high_freq_mel, num_filters + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((num_filters, n_fft // 2 + 1), dtype=np.float32)
    for index in range(1, num_filters + 1):
        left, centre, right = bin_points[index - 1 : index + 2]
        for bin_index in range(left, centre):
            if centre != left:
                fbank[index - 1, bin_index] = (bin_index - left) / (centre - left)
        for bin_index in range(centre, right):
            if right != centre:
                fbank[index - 1, bin_index] = (right - bin_index) / (right - centre)
    return fbank


def _clean_voice_vector(feature):
    """Normalises a feature vector, upgrading legacy 71-D encodings on the fly.

    Returns ``None`` for anything that is not a finite vector of a known
    dimension: an unknown shape cannot be compared meaningfully, and silently
    resizing it would fabricate a score.
    """
    if feature is None:
        return None
    try:
        array = np.asarray(feature, dtype=np.float32).flatten()
    except (TypeError, ValueError):
        return None

    if array.size == 0 or not np.all(np.isfinite(array)):
        return None

    if array.size == LEGACY_EMBEDDING_DIM:
        # Keep MFCC means/stddevs, deltas, and the spectral/pitch tail.
        subset = np.concatenate(
            [array[1:13], array[13:26], array[26:39], array[65:71]]
        )
        return normalize_vector(subset)
    if array.size == EMBEDDING_DIM:
        return normalize_vector(array)
    return None


def _clean_ecapa_embedding(feature):
    if feature is None:
        return None
    try:
        array = np.asarray(feature, dtype=np.float32).flatten()
    except (TypeError, ValueError):
        return None
    if array.size != ECAPA_EMBEDDING_DIM or not np.all(np.isfinite(array)):
        return None
    normalized = normalize_vector(array)
    return normalized if np.linalg.norm(normalized) > 0 else None


class VoiceModelUnavailable(RuntimeError):
    """Raised when the SpeechBrain ECAPA model cannot be loaded or run."""


# ─────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────


def _extract_speaker_embedding(audio_data, sample_rate: int):
    """Extracts the 44-D speaker embedding, or ``None`` for silent input."""
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    audio_data = _to_float_audio(audio_data)
    if audio_data is None or audio_data.size == 0:
        print("[VOICE] Audio payload contained no samples.")
        return None

    if len(audio_data) < sample_rate * VOICE_MIN_SECONDS:
        print(
            f"[VOICE] Sample too short ({len(audio_data) / sample_rate:.2f}s); "
            f"need at least {VOICE_MIN_SECONDS:.1f}s of speech."
        )
        return None

    # Silence must be judged on the raw signal: pre-emphasis attenuates the
    # low-frequency bulk of speech by up to ~20x, so checking afterwards would
    # reject normal recordings as "silent".
    raw_rms = float(np.sqrt(np.mean(audio_data ** 2)))
    if raw_rms < LEGACY_MIN_RMS_ENERGY:
        print(f"[VOICE] Silence/noise detected (RMS: {raw_rms:.5f}).")
        return None

    # Pre-emphasis boosts high-frequency formant detail; then remove DC offset.
    audio_data = np.append(audio_data[0], audio_data[1:] - 0.97 * audio_data[:-1])
    audio_data = audio_data - np.mean(audio_data)
    rms_energy = float(np.sqrt(np.mean(audio_data ** 2)))

    frames = _frame_signal(audio_data, sample_rate)
    speech_frames = _keep_speech_frames(frames)
    speech_frames = speech_frames * np.hamming(frames.shape[1])

    n_fft = 512
    magnitude = np.abs(rfft(speech_frames, n=n_fft, axis=1))
    power = (magnitude ** 2) / float(n_fft)

    mfcc_all, mfcc_mean, mfcc_std, delta_mean = _mfcc_features(
        power, n_fft, sample_rate
    )
    spectral = _spectral_features(power, speech_frames, sample_rate, n_fft)
    pitch = _pitch_feature(audio_data, sample_rate)

    vector = np.concatenate(
        [mfcc_mean, mfcc_std, delta_mean, [*spectral, pitch, rms_energy]]
    ).astype(np.float32)
    return normalize_vector(vector)


def _to_float_audio(audio_data):
    if audio_data.dtype == np.int16:
        return audio_data.astype(np.float32) / 32768.0
    if audio_data.dtype == np.int32:
        return audio_data.astype(np.float32) / 2147483648.0
    if audio_data.dtype not in (np.float32, np.float64):
        return audio_data.astype(np.float32)
    return audio_data.astype(np.float32)


def _frame_signal(audio_data, sample_rate: int) -> np.ndarray:
    frame_length = int(0.025 * sample_rate)
    frame_step = int(0.010 * sample_rate)
    num_frames = max(1, 1 + int((len(audio_data) - frame_length) / frame_step))
    frames = np.zeros((num_frames, frame_length), dtype=np.float32)
    for index in range(num_frames):
        start = index * frame_step
        end = min(start + frame_length, len(audio_data))
        frames[index, : end - start] = audio_data[start:end]
    return frames


def _keep_speech_frames(frames: np.ndarray) -> np.ndarray:
    """Energy-based voice activity detection."""
    energies = np.sum(frames ** 2, axis=1)
    max_energy = float(np.max(energies)) if len(energies) else 0.0
    if max_energy < 1e-4:
        return frames

    mask = energies > (0.04 * max_energy)
    if np.sum(mask) < 5:
        mask = energies > (0.01 * max_energy)
    return frames if np.sum(mask) < 3 else frames[mask]


def _mfcc_features(power: np.ndarray, n_fft: int, sample_rate: int):
    filterbank = _get_mel_filterbank(26, n_fft, sample_rate)
    filter_energies = np.dot(power, filterbank.T)
    filter_energies = np.where(
        filter_energies == 0, np.finfo(float).eps, filter_energies
    )

    mfcc_all = dct(np.log(filter_energies), type=2, axis=1, norm="ortho")[:, :13]
    mfcc_mean = np.mean(mfcc_all[:, 1:], axis=0)  # drop coefficient 0 (loudness)
    mfcc_std = np.std(mfcc_all, axis=0)

    if len(mfcc_all) > 2:
        delta = np.diff(mfcc_all, axis=0, prepend=mfcc_all[:1])
    else:
        delta = np.zeros_like(mfcc_all)
    return mfcc_all, mfcc_mean, mfcc_std, np.mean(delta, axis=0)


def _spectral_features(power, speech_frames, sample_rate, n_fft):
    frequencies = rfftfreq(n_fft, d=1.0 / sample_rate)
    total_power = np.sum(power, axis=1, keepdims=True) + 1e-10
    centroids = np.sum(power * frequencies, axis=1, keepdims=True) / total_power
    centroid_mean = float(np.mean(centroids)) / (sample_rate / 2.0)
    centroid_std = float(np.std(centroids)) / (sample_rate / 2.0)

    zcr = np.mean(np.abs(np.diff(np.sign(speech_frames), axis=1)), axis=1) / 2.0
    return [centroid_mean, centroid_std, float(np.mean(zcr)), float(np.std(zcr))]


def _pitch_feature(audio_data, sample_rate: int) -> float:
    """Estimates F0 in [75, 400] Hz via autocorrelation and returns it normalised."""
    sample = audio_data[: min(len(audio_data), sample_rate)]
    correlation = np.correlate(sample, sample, mode="full")
    correlation = correlation[len(correlation) // 2 :]

    min_lag = int(sample_rate / 400)
    max_lag = int(sample_rate / 75)
    if max_lag >= len(correlation):
        return 150.0 / 400.0

    peak = min_lag + int(np.argmax(correlation[min_lag:max_lag]))
    return float(sample_rate / peak / 400.0) if peak > 0 else 150.0 / 400.0


def extract_legacy_voice_features_from_wav_bytes(wav_bytes):
    """Extracts the pre-ECAPA acoustic vector for existing voter templates."""
    if not wav_bytes or len(wav_bytes) < 44:
        return None
    try:
        sample_rate, audio_data = wavfile.read(io.BytesIO(wav_bytes))
        return _extract_speaker_embedding(audio_data, sample_rate)
    except Exception as error:
        print(f"[VOICE] Error decoding audio bytes: {error}")
        return None


def _load_ecapa_model():
    global _ecapa_model
    with _ecapa_model_lock:
        if _ecapa_model is not None:
            return _ecapa_model
        try:
            from speechbrain.inference.classifiers import EncoderClassifier
            from speechbrain.utils.fetching import FetchConfig, LocalStrategy

            os.makedirs(VOICE_MODEL_CACHE_DIR, exist_ok=True)
            _ecapa_model = EncoderClassifier.from_hparams(
                source=ECAPA_MODEL_SOURCE,
                savedir=VOICE_MODEL_CACHE_DIR,
                run_opts={"device": "cpu"},
                local_strategy=LocalStrategy.COPY,
                fetch_config=FetchConfig(revision=ECAPA_MODEL_REVISION),
            )
        except Exception as error:
            raise VoiceModelUnavailable(
                "SpeechBrain ECAPA-TDNN could not be loaded. Install the project "
                "requirements and ensure the model can be downloaded or is cached."
            ) from error
        return _ecapa_model


def _extract_ecapa_embedding(audio_data, sample_rate: int, diagnostics=None):
    sample_count = int(audio_data.shape[0])
    if diagnostics is not None:
        diagnostics.update(
            sample_rate=sample_rate,
            samples=sample_count,
            duration_seconds=round(float(sample_count / sample_rate), 2),
        )
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)
    audio_data = _to_float_audio(audio_data)
    if audio_data.size == 0:
        if diagnostics is not None:
            diagnostics.update(rms=0.0, peak=0.0)
            diagnostics["reason"] = "The WAV file contains no audio samples."
        return None
    raw_rms = float(np.sqrt(np.mean(audio_data ** 2)))
    peak = float(np.max(np.abs(audio_data)))
    if diagnostics is not None:
        diagnostics.update(
            sample_rate=sample_rate,
            rms=round(raw_rms, 6),
            peak=round(peak, 6),
        )
    if len(audio_data) < sample_rate * VOICE_MIN_SECONDS:
        if diagnostics is not None:
            diagnostics["reason"] = (
                f"Recording duration {audio_data.size / sample_rate:.2f}s is below "
                f"the {VOICE_MIN_SECONDS:.1f}s minimum."
            )
        print(
            f"[VOICE] ECAPA sample too short "
            f"({len(audio_data) / sample_rate:.2f}s); "
            f"need at least {VOICE_MIN_SECONDS:.1f}s."
        )
        return None
    if raw_rms < MIN_RMS_ENERGY:
        if diagnostics is not None:
            diagnostics["reason"] = (
                f"Recording level is too low (RMS {raw_rms:.6f}; "
                f"minimum {MIN_RMS_ENERGY:.3f}). Check the selected microphone "
                "and its input level."
            )
        print(
            f"[VOICE] Recording is too quiet or silent "
            f"(RMS {raw_rms:.5f}; minimum {MIN_RMS_ENERGY:.5f})."
        )
        return None

    if sample_rate != ECAPA_SAMPLE_RATE:
        from math import gcd

        divisor = gcd(sample_rate, ECAPA_SAMPLE_RATE)
        audio_data = resample_poly(
            audio_data,
            ECAPA_SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32)

    try:
        result = _encode_ecapa_audio(audio_data)
    except VoiceModelUnavailable:
        raise
    except Exception as error:
        raise VoiceModelUnavailable(
            "SpeechBrain ECAPA-TDNN failed to extract a voice embedding."
        ) from error
    embedding = _clean_ecapa_embedding(result)
    if embedding is None:
        if diagnostics is not None:
            diagnostics["reason"] = (
                "SpeechBrain could not produce a valid voice embedding from "
                "this recording. Try recording again."
            )
        dimension = np.asarray(result).size if result is not None else 0
        print(
            f"[VOICE] ECAPA returned an invalid embedding "
            f"(expected {ECAPA_EMBEDDING_DIM} finite values, got {dimension})."
        )
    return embedding


def _encode_ecapa_audio(audio_data):
    import torch

    signal = torch.from_numpy(audio_data).unsqueeze(0)
    with _ecapa_model_lock:
        embedding = _load_ecapa_model().encode_batch(signal)
    return embedding.detach().cpu().numpy().reshape(-1)


def extract_voice_features_from_wav_bytes(wav_bytes, diagnostics=None):
    """Decodes WAV bytes and extracts a SpeechBrain ECAPA-TDNN embedding."""
    if not wav_bytes or len(wav_bytes) < 44:
        if diagnostics is not None:
            diagnostics.update(
                payload_bytes=len(wav_bytes) if wav_bytes else 0,
                reason="No valid voice WAV file was uploaded. Record a sample first.",
            )
        print("[VOICE] WAV payload missing or too small to contain audio.")
        return None
    if diagnostics is not None:
        diagnostics["payload_bytes"] = len(wav_bytes)
    try:
        sample_rate, audio_data = wavfile.read(io.BytesIO(wav_bytes))
    except (EOFError, ValueError, OSError) as error:
        if diagnostics is not None:
            diagnostics["reason"] = (
                f"Uploaded audio is not a readable WAV file ({error}). "
                "Record a new voice sample."
            )
        print(f"[VOICE] Error decoding audio bytes: {error}")
        return None
    if sample_rate <= 0:
        if diagnostics is not None:
            diagnostics["reason"] = "Uploaded WAV has an invalid sample rate."
        print(f"[VOICE] Invalid audio sample rate: {sample_rate}.")
        return None
    if diagnostics is not None:
        diagnostics["channels"] = (
            int(audio_data.shape[1]) if len(audio_data.shape) > 1 else 1
        )
    return _extract_ecapa_embedding(audio_data, sample_rate, diagnostics)


def serialize_voice_features(features):
    if features is None:
        return None
    cleaned = _clean_ecapa_embedding(features)
    if cleaned is None:
        return None
    return pickle.dumps(
        {
            "engine": ECAPA_ENGINE,
            "model": ECAPA_MODEL_SOURCE,
            "revision": ECAPA_MODEL_REVISION,
            "embedding": cleaned,
        }
    )


def deserialize_voice_features(features_bytes):
    if not features_bytes:
        return None
    try:
        value = safe_unpickle(features_bytes, label="voice template")
    except Exception as error:
        print(f"[VOICE] Deserialization error: {error}")
        return None
    if isinstance(value, dict):
        if (
            value.get("engine") != ECAPA_ENGINE
            or value.get("model") != ECAPA_MODEL_SOURCE
            or value.get("revision") != ECAPA_MODEL_REVISION
        ):
            return None
        embedding = _clean_ecapa_embedding(value.get("embedding"))
        if embedding is None:
            return None
        return {"engine": ECAPA_ENGINE, "embedding": embedding}
    return _clean_voice_vector(value)


def _template_features(value):
    if isinstance(value, dict):
        if value.get("engine") == ECAPA_ENGINE:
            embedding = _clean_ecapa_embedding(value.get("embedding"))
            return {ECAPA_ENGINE: embedding} if embedding is not None else {}
        features = {}
        for engine, embedding in value.items():
            if engine == ECAPA_ENGINE:
                cleaned = _clean_ecapa_embedding(embedding)
            elif engine == LEGACY_ENGINE:
                cleaned = _clean_voice_vector(embedding)
            else:
                continue
            if cleaned is not None:
                features[engine] = cleaned
        return features
    legacy = _clean_voice_vector(value)
    return {LEGACY_ENGINE: legacy} if legacy is not None else {}


def _similarity_score(engine: str, first, second) -> float:
    if engine == ECAPA_ENGINE:
        left = _clean_ecapa_embedding(first)
        right = _clean_ecapa_embedding(second)
        if left is None or right is None:
            return 0.0
        cosine = float(np.dot(left, right))
        # Calibrated mapping: ECAPA cosine similarity for different speakers
        # typically falls in [0.05, 0.28]; genuine same-speaker matches are
        # usually >= 0.35.  We map:
        #   cosine <= 0.0  -> 0%
        #   cosine  = 0.10 -> ~8%
        #   cosine  = 0.25 -> ~30%  (SpeechBrain threshold = not a match)
        #   cosine  = 0.35 -> ~55%
        #   cosine  = 0.50 -> ~80%
        #   cosine >= 0.65 -> 100%
        if cosine <= 0.0:
            score = 0.0
        elif cosine <= 0.10:
            score = (cosine / 0.10) * 8.0
        elif cosine <= 0.25:
            score = 8.0 + ((cosine - 0.10) / 0.15) * 22.0
        elif cosine <= 0.40:
            score = 30.0 + ((cosine - 0.25) / 0.15) * 35.0
        elif cosine <= 0.55:
            score = 65.0 + ((cosine - 0.40) / 0.15) * 25.0
        else:
            score = min(100.0, 90.0 + ((cosine - 0.55) / 0.45) * 10.0)
        return round(float(score), 1)

    left = _clean_voice_vector(first)
    right = _clean_voice_vector(second)
    if left is None or right is None or left.size != right.size:
        return 0.0
    similarity = float(np.dot(left, right))
    # Legacy MFCC: different speakers typically score 0.3-0.6 cosine.
    # Recalibrate so a score >= threshold (70%) requires genuine similarity >= 0.80.
    if similarity <= 0.20:
        score = max(0.0, (similarity / 0.20) * 10.0)
    elif similarity <= 0.50:
        score = 10.0 + ((similarity - 0.20) / 0.30) * 20.0
    elif similarity <= 0.75:
        score = 30.0 + ((similarity - 0.50) / 0.25) * 40.0
    else:
        score = min(100.0, 70.0 + ((similarity - 0.75) / 0.25) * 30.0)
    return round(score, 1)


def calculate_voice_similarity(feat_a, feat_b) -> float:
    """Returns the calibrated score for the compatible voice-template engine."""
    first = _template_features(feat_a)
    second = _template_features(feat_b)
    shared_engines = first.keys() & second.keys()
    if not shared_engines:
        return 0.0
    return max(
        _similarity_score(engine, first[engine], second[engine])
        for engine in shared_engines
    )


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────


def enroll_voice(audio_bytes=None, diagnostics=None):
    """Enrols a voice template from WAV bytes, or returns ``None``."""
    if audio_bytes:
        features = extract_voice_features_from_wav_bytes(audio_bytes, diagnostics)
        if features is not None:
            print("[VOICE] SpeechBrain ECAPA-TDNN voiceprint extracted and enrolled.")
            return serialize_voice_features(features)
        print("[VOICE WARNING] Audio was silent or invalid; no template stored.")
    elif diagnostics is not None:
        diagnostics.update(
            payload_bytes=0,
            reason="No voice WAV file was uploaded. Record a sample first.",
        )

    print("[VOICE] No valid audio provided for enrolment; template will be empty.")
    return None


def verify_voice(enrolled_bytes, audio_bytes=None):
    """Strict 1:1 speaker verification -> ``(authenticated, score)``.

    A voter with no enrolled voiceprint is not gated on this modality, which is
    reported as ``(True, None)``. A template that exists but cannot be read is a
    different case: it fails closed rather than silently passing.
    """
    if not enrolled_bytes:
        print("[VOICE] No enrolled voiceprint; voice is not gated for this voter.")
        return True, None

    enrolled = deserialize_voice_features(enrolled_bytes)
    if enrolled is None:
        print("[VOICE] Stored voiceprint is unreadable; verification fails closed.")
        return False, 0.0

    if not audio_bytes or len(audio_bytes) < 44:
        print("[VOICE] No audio payload received for verification.")
        return False, 0.0

    template = _template_features(enrolled)
    engine = next(iter(template), None)
    if engine == ECAPA_ENGINE:
        live_embedding = extract_voice_features_from_wav_bytes(audio_bytes)
        live = (
            {ECAPA_ENGINE: live_embedding}
            if live_embedding is not None
            else {}
        )
        threshold = VOICE_THRESHOLD
    elif engine == LEGACY_ENGINE:
        live_embedding = extract_legacy_voice_features_from_wav_bytes(audio_bytes)
        live = {LEGACY_ENGINE: live_embedding} if live_embedding is not None else {}
        threshold = VOICE_THRESHOLD
    else:
        return False, 0.0

    if not live:
        print("[VOICE] No audible speech detected; verification failed.")
        return False, 0.0

    score = calculate_voice_similarity(enrolled, live)
    matched = score >= threshold
    print(
        f"[VOICE] 1:1 Speaker Verification: {score}% "
        f"(Threshold: {threshold}%) -> {'PASS' if matched else 'FAIL'}"
    )
    return matched, score


def _get_voice_feat_from_input(voice_input):
    if voice_input is None:
        return None
    if isinstance(voice_input, np.ndarray):
        return _template_features(voice_input)
    if isinstance(voice_input, dict):
        return _template_features(voice_input)
    if isinstance(voice_input, (bytes, bytearray)):
        payload = bytes(voice_input)
        # A WAV container is audio; anything else may be a serialized template.
        if payload[:4] != b"RIFF":
            features = deserialize_voice_features(payload)
            if features is not None:
                return _template_features(features)
        legacy = extract_legacy_voice_features_from_wav_bytes(payload)
        ecapa = extract_voice_features_from_wav_bytes(payload)
        result = {}
        if legacy is not None:
            result[LEGACY_ENGINE] = legacy
        if ecapa is not None:
            result[ECAPA_ENGINE] = ecapa
        return result or None
    return None


def _features_for_engines(voice_input, engines):
    if isinstance(voice_input, (bytes, bytearray)) and bytes(voice_input)[:4] == b"RIFF":
        payload = bytes(voice_input)
        features = {}
        for engine in engines:
            extractor = (
                extract_legacy_voice_features_from_wav_bytes
                if engine == LEGACY_ENGINE
                else extract_voice_features_from_wav_bytes
            )
            embedding = extractor(payload)
            if embedding is not None:
                features[engine] = embedding
        return features

    return _get_voice_feat_from_input(voice_input) or {}


def _best_voice_match(
    feat,
    voters: Sequence[Dict[str, Any]],
    threshold: float,
    exclude_aadhaar: Optional[str] = None,
    claimed_aadhaar: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    best_voter = None
    best_score = 0.0
    decoded_voters = []
    required_engines = set()

    for voter in voters:
        if not voter.get("voice_encoding"):
            continue
        stored_aadhaar = normalize_aadhaar(voter.get("aadhaar_number"))
        if exclude_aadhaar and stored_aadhaar == normalize_aadhaar(exclude_aadhaar):
            continue

        stored = deserialize_voice_features(voter["voice_encoding"])
        if stored is None:
            continue
        stored_features = _template_features(stored)
        required_engines.update(stored_features)
        decoded_voters.append((voter, stored_features))

    probe_features = _features_for_engines(feat, required_engines)

    for voter, stored_features in decoded_voters:
        shared_engines = probe_features.keys() & stored_features.keys()
        score = max(
            (
                _similarity_score(
                    engine, probe_features[engine], stored_features[engine]
                )
                for engine in shared_engines
            ),
            default=0.0,
        )
        if score > best_score:
            best_score, best_voter = score, voter

    if best_voter is None or best_score < threshold:
        return None

    return {
        "voter_id": best_voter.get("voter_id"),
        "name": best_voter.get("name", "Unknown voter"),
        "aadhaar_number": mask_aadhaar(best_voter.get("aadhaar_number")),
        "score": round(best_score, 1),
        "has_voted": bool(best_voter.get("has_voted", False)),
        "matches_claimed": matches_claimed(
            best_voter.get("aadhaar_number"), claimed_aadhaar
        ),
    }


def check_duplicate_voice(new_voice_bytes, threshold: Optional[float] = None):
    """Checks a newly recorded voice against all registered voters."""
    if new_voice_bytes is None:
        return False, None

    threshold = VOICE_DUPLICATE_THRESHOLD if threshold is None else threshold
    from database.db import get_all_voters_voice_encodings

    match = _best_voice_match(
        new_voice_bytes, get_all_voters_voice_encodings(), threshold
    )
    if match:
        print(
            f"[VOICE SECURITY ALERT] Duplicate voice detected! Matches registered "
            f"voter '{match['name']}' (Aadhaar: {match['aadhaar_number']}) with "
            f"similarity {match['score']:.1f}%"
        )
        return True, match
    return False, None


def best_voice_match(
    voice_input,
    threshold: float = 0.0,
    exclude_aadhaar: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Returns the closest enrolled voiceprint regardless of the duplicate gate."""
    from database.db import get_all_voters_voice_encodings

    return _best_voice_match(
        voice_input,
        get_all_voters_voice_encodings(),
        threshold,
        exclude_aadhaar=exclude_aadhaar,
    )


def check_duplicate_voice_vote(voice_input, threshold: Optional[float] = None):
    """Checks whether a voice sample matches a voter who has already voted."""
    if voice_input is None:
        return False, None

    threshold = VOICE_DUPLICATE_THRESHOLD if threshold is None else threshold
    from database.db import get_voted_voters_voice_encodings

    match = _best_voice_match(
        voice_input, get_voted_voters_voice_encodings(), threshold
    )
    if match:
        print(
            f"[VOICE SECURITY ALERT] Duplicate vote attempt blocked! Voice matches "
            f"voter '{match['name']}' ({match['aadhaar_number']}) who has ALREADY "
            f"voted. Match score: {match['score']:.1f}%"
        )
        return True, match
    return False, None


def detect_voice_owner(
    voice_input, claimed_aadhaar=None, threshold: Optional[float] = None
):
    """Detects whether a voice belongs to a different registered voter."""
    if voice_input is None:
        return False, None

    threshold = VOICE_DUPLICATE_THRESHOLD if threshold is None else threshold
    from database.db import get_all_voters_voice_encodings

    match = _best_voice_match(
        voice_input,
        get_all_voters_voice_encodings(),
        threshold,
        exclude_aadhaar=claimed_aadhaar,
    )
    if match:
        print(
            f"[VOICE SECURITY ALERT] Impersonation detected! Voice belongs to "
            f"'{match['name']}' ({match['aadhaar_number']}), not claimed Aadhaar "
            f"{claimed_aadhaar}. Match score: {match['score']:.1f}%"
        )
        return True, match
    return False, None
