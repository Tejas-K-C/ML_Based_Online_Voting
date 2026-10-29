"""Speaker verification and voice-duplicate detection.

The embedding is a 44-dimensional L2-normalised acoustic fingerprint built from
MFCC statistics, delta MFCCs, spectral shape, zero-crossing rate, pitch, and
speech energy.
"""

from __future__ import annotations

import io
import os
import pickle
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.fft import dct, rfft, rfftfreq
from scipy.io import wavfile

from config import VOICE_DIR, VOICE_DUPLICATE_THRESHOLD, VOICE_THRESHOLD
from modules.common import mask_aadhaar, normalize_vector

os.makedirs(VOICE_DIR, exist_ok=True)

SAMPLE_RATE_FALLBACK = 16000
MIN_AUDIO_SECONDS = 0.4
MIN_RMS_ENERGY = 0.008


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
    """Normalises a feature vector, upgrading legacy 71-D encodings on the fly."""
    if feature is None:
        return None
    if not isinstance(feature, np.ndarray):
        return feature

    if len(feature) == 71:
        # Keep MFCC means/stddevs, deltas, and the spectral/pitch tail.
        subset = np.concatenate(
            [feature[1:13], feature[13:26], feature[26:39], feature[65:71]]
        )
        return normalize_vector(subset)
    if len(feature) == 44:
        return normalize_vector(feature)
    return feature


# ─────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────


def _extract_speaker_embedding(audio_data, sample_rate: int):
    """Extracts the 44-D speaker embedding, or ``None`` for silent input."""
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    audio_data = _to_float_audio(audio_data)
    if audio_data is None:
        return None

    # Pre-emphasis boosts high-frequency formant detail; then remove DC offset.
    audio_data = np.append(audio_data[0], audio_data[1:] - 0.97 * audio_data[:-1])
    audio_data = audio_data - np.mean(audio_data)

    if len(audio_data) < sample_rate * MIN_AUDIO_SECONDS:
        return None

    rms_energy = float(np.sqrt(np.mean(audio_data ** 2)))
    if rms_energy < MIN_RMS_ENERGY:
        print(f"[VOICE] Silence/noise detected (RMS: {rms_energy:.5f}).")
        return None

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


def extract_voice_features_from_wav_bytes(wav_bytes):
    """Decodes WAV bytes and extracts the speaker embedding."""
    if not wav_bytes or len(wav_bytes) < 44:
        return None
    try:
        sample_rate, audio_data = wavfile.read(io.BytesIO(wav_bytes))
        return _extract_speaker_embedding(audio_data, sample_rate)
    except Exception as error:
        print(f"[VOICE] Error decoding audio bytes: {error}")
        return None


def serialize_voice_features(features):
    if features is None:
        return None
    return pickle.dumps(_clean_voice_vector(features))


def deserialize_voice_features(features_bytes):
    if not features_bytes:
        return None
    try:
        return _clean_voice_vector(pickle.loads(features_bytes))
    except Exception as error:
        print(f"[VOICE] Deserialization error: {error}")
        return None


def calculate_voice_similarity(feat_a, feat_b) -> float:
    """Returns a calibrated 0-100 speaker similarity score."""
    first = _clean_voice_vector(feat_a)
    second = _clean_voice_vector(feat_b)
    if first is None or second is None:
        return 0.0

    similarity = float(np.dot(first, second))
    if similarity <= 0.15:
        score = max(0.0, (similarity / 0.15) * 15.0)
    elif similarity <= 0.55:
        score = 15.0 + ((similarity - 0.15) / 0.40) * 40.0
    else:
        score = min(100.0, 55.0 + ((similarity - 0.55) / 0.45) * 45.0)
    return round(score, 1)


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────


def enroll_voice(audio_bytes=None):
    """Enrols a voice template from WAV bytes, or returns ``None``."""
    if audio_bytes:
        features = extract_voice_features_from_wav_bytes(audio_bytes)
        if features is not None:
            print("[VOICE] Unique vocal tract voiceprint extracted and enrolled.")
            return serialize_voice_features(features)
        print("[VOICE WARNING] Audio was silent or invalid; no template stored.")

    print("[VOICE] No valid audio provided for enrolment; template will be empty.")
    return None


def verify_voice(enrolled_bytes, audio_bytes=None):
    """Strict 1:1 speaker verification -> ``(authenticated, score)``."""
    if not enrolled_bytes:
        return True, None

    enrolled = deserialize_voice_features(enrolled_bytes)
    if enrolled is None:
        return True, None

    if not audio_bytes or len(audio_bytes) < 44:
        print("[VOICE] No audio payload received for verification.")
        return False, 0.0

    live = extract_voice_features_from_wav_bytes(audio_bytes)
    if live is None:
        print("[VOICE] No audible speech detected; verification failed.")
        return False, 0.0

    score = calculate_voice_similarity(enrolled, live)
    matched = score >= VOICE_THRESHOLD
    print(
        f"[VOICE] 1:1 Speaker Verification: {score}% "
        f"(Threshold: {VOICE_THRESHOLD}%) -> {'PASS' if matched else 'FAIL'}"
    )
    return matched, score


def _get_voice_feat_from_input(voice_input):
    if voice_input is None:
        return None
    if isinstance(voice_input, np.ndarray):
        return _clean_voice_vector(voice_input)
    if isinstance(voice_input, (bytes, bytearray)):
        features = deserialize_voice_features(voice_input)
        if features is not None:
            return features
        return _clean_voice_vector(extract_voice_features_from_wav_bytes(voice_input))
    return None


def _best_voice_match(
    feat,
    voters: Sequence[Dict[str, Any]],
    threshold: float,
    exclude_aadhaar: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    best_voter = None
    best_score = 0.0

    for voter in voters:
        if not voter.get("voice_encoding"):
            continue
        if (
            exclude_aadhaar
            and str(voter.get("aadhaar_number", "")).strip()
            == str(exclude_aadhaar).strip()
        ):
            continue

        stored = deserialize_voice_features(voter["voice_encoding"])
        if stored is None:
            continue

        score = calculate_voice_similarity(feat, stored)
        if score > best_score:
            best_score, best_voter = score, voter

    if best_voter is None or best_score < threshold:
        return None

    return {
        "voter_id": best_voter.get("voter_id"),
        "name": best_voter["name"],
        "aadhaar_number": mask_aadhaar(best_voter.get("aadhaar_number")),
        "raw_aadhaar": best_voter.get("aadhaar_number"),
        "score": round(best_score, 1),
        "has_voted": bool(best_voter.get("has_voted", False)),
    }


def check_duplicate_voice(new_voice_bytes, threshold: Optional[float] = None):
    """Checks a newly recorded voice against all registered voters."""
    if new_voice_bytes is None:
        return False, None

    threshold = VOICE_DUPLICATE_THRESHOLD if threshold is None else threshold
    feat = _get_voice_feat_from_input(new_voice_bytes)
    if feat is None:
        return False, None

    from database.db import get_all_voters_voice_encodings

    match = _best_voice_match(feat, get_all_voters_voice_encodings(), threshold)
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
    feat = _get_voice_feat_from_input(voice_input)
    if feat is None:
        return None

    from database.db import get_all_voters_voice_encodings

    return _best_voice_match(
        feat,
        get_all_voters_voice_encodings(),
        threshold,
        exclude_aadhaar=exclude_aadhaar,
    )


def check_duplicate_voice_vote(voice_input, threshold: Optional[float] = None):
    """Checks whether a voice sample matches a voter who has already voted."""
    if voice_input is None:
        return False, None

    threshold = VOICE_DUPLICATE_THRESHOLD if threshold is None else threshold
    feat = _get_voice_feat_from_input(voice_input)
    if feat is None:
        return False, None

    from database.db import get_voted_voters_voice_encodings

    match = _best_voice_match(feat, get_voted_voters_voice_encodings(), threshold)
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
    feat = _get_voice_feat_from_input(voice_input)
    if feat is None:
        return False, None

    from database.db import get_all_voters_voice_encodings

    match = _best_voice_match(
        feat,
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
