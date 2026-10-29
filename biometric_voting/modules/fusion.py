"""Score-level fusion and final authentication decision logic."""

from __future__ import annotations

from typing import Optional, Tuple

from config import (
    FACE_THRESHOLD,
    FINGERPRINT_THRESHOLD,
    FUSION_THRESHOLD,
    ML_CONFIDENCE_MIN,
    VOICE_THRESHOLD,
)

# Weights are relative; only modalities that are actually supplied are included.
DEFAULT_WEIGHTS = {"face": 0.5, "fingerprint": 0.25, "voice": 0.25}


def fuse_scores(
    face_score: Optional[float],
    fingerprint_score: Optional[float] = None,
    voice_score: Optional[float] = None,
    face_weight: float = DEFAULT_WEIGHTS["face"],
    fp_weight: float = DEFAULT_WEIGHTS["fingerprint"],
    voice_weight: float = DEFAULT_WEIGHTS["voice"],
) -> float:
    """Combines available modality scores into a weighted 0-100 composite."""
    values, weights = [], []

    for value, weight in (
        (face_score, face_weight),
        (fingerprint_score, fp_weight),
        (voice_score, voice_weight),
    ):
        if value is not None:
            values.append(float(value))
            weights.append(weight)

    total_weight = sum(weights)
    if not values or total_weight == 0:
        return 0.0
    return round(sum(v * w for v, w in zip(values, weights)) / total_weight, 2)


def make_decision(
    face_score: Optional[float],
    fingerprint_score: Optional[float],
    voice_score: Optional[float],
    ml_prediction: bool,
    ml_confidence: Optional[float],
    *,
    face_passed: Optional[bool] = None,
    fingerprint_passed: Optional[bool] = None,
    voice_passed: Optional[bool] = None,
) -> Tuple[bool, float, float, str]:
    """Applies per-modality gates plus the fused threshold and ML confidence.

    The optional ``*_passed`` flags let callers surface security-gate failures
    (liveness, snapshot, duplicate-owner checks) even when the underlying score
    is high. They are optional for backwards compatibility with callers that
    only have scores.

    Returns ``(authenticated, fused_score, ml_confidence, reason)``.
    """
    face_value = _as_float(face_score)
    fingerprint_value = _as_optional_float(fingerprint_score)
    voice_value = _as_optional_float(voice_score)
    confidence = _as_float(ml_confidence)

    fused_score = fuse_scores(face_value, fingerprint_value, voice_value)
    reasons = []

    if face_passed is False:
        reasons.append("Face security gate failed")
    if fingerprint_passed is False:
        reasons.append("Fingerprint security gate failed")
    if voice_passed is False:
        reasons.append("Voice security gate failed")
    if face_value < FACE_THRESHOLD:
        reasons.append(f"Face score {face_value:.1f}% < threshold {FACE_THRESHOLD}%")
    if fingerprint_value is not None and fingerprint_value < FINGERPRINT_THRESHOLD:
        reasons.append(
            f"Fingerprint score {fingerprint_value:.1f}% "
            f"< threshold {FINGERPRINT_THRESHOLD}%"
        )
    if voice_value is not None and voice_value < VOICE_THRESHOLD:
        reasons.append(
            f"Voice score {voice_value:.1f}% < threshold {VOICE_THRESHOLD}%"
        )
    if fused_score < FUSION_THRESHOLD:
        reasons.append(
            f"Fused score {fused_score:.1f}% < threshold {FUSION_THRESHOLD}%"
        )
    if not ml_prediction and confidence < ML_CONFIDENCE_MIN:
        reasons.append("ML model classified as imposter")

    authenticated = not reasons
    reason = "All checks passed" if authenticated else " | ".join(reasons)
    print(
        f"[TRI-MODAL FUSION] Face:{face_value} FP:{fingerprint_value} "
        f"Voice:{voice_value} Fused:{fused_score} MLConf:{confidence:.2f} "
        f"-> {authenticated}"
    )
    return authenticated, fused_score, confidence, reason


def _as_float(value: Optional[float]) -> float:
    return float(value) if value is not None else 0.0


def _as_optional_float(value: Optional[float]) -> Optional[float]:
    return float(value) if value is not None else None
