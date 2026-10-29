"""Immediate per-modality match scores for the biometric capture cards.

Authentication produces a true 1:1 score against the voter's enrolled
template. Registration has no template for the person yet, so it reports the
closest 1:N similarity against existing voters, which is also the signal the
duplicate gate uses.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from config import (
    FACE_DUPLICATE_THRESHOLD,
    FACE_THRESHOLD,
    FINGERPRINT_DUPLICATE_THRESHOLD,
    FINGERPRINT_THRESHOLD,
    VOICE_DUPLICATE_THRESHOLD,
    VOICE_THRESHOLD,
)
from modules.common import normalize_aadhaar
from modules.face_module import best_face_match, compare_faces
from modules.fingerprint_module import best_fingerprint_match, verify_fingerprint
from modules.voice_module import best_voice_match, verify_voice

MODALITIES = ("face", "fingerprint", "voice")
MODES = ("authenticate", "register")


def score_modality(
    modality: str,
    *,
    mode: str,
    voter: Optional[Dict[str, Any]] = None,
    aadhaar: str = "",
    face: Any = None,
    fingerprint: Any = None,
    voice: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Scores one freshly captured modality and returns a JSON-safe payload."""
    if modality not in MODALITIES:
        raise ValueError(f"Unknown biometric modality: {modality}")
    if mode not in MODES:
        raise ValueError(f"Unknown scoring mode: {mode}")

    if modality == "face":
        return _score_face(mode, voter, aadhaar, face)
    if modality == "fingerprint":
        return _score_fingerprint(mode, voter, aadhaar, fingerprint)
    return _score_voice(mode, voter, aadhaar, voice)


# ── Face ────────────────────────────────────────────────────────


def _score_face(mode, voter, aadhaar, face) -> Dict[str, Any]:
    if not face:
        return _missing("face", mode, "Capture a face snapshot first.")

    if mode == "authenticate":
        if not voter or not voter.get("face_encoding"):
            return _no_template("face", mode, FACE_THRESHOLD, "face")
        passed, score = compare_faces(
            voter.get("face_encoding"),
            voter.get("face_snapshot"),
            image_input=face,
        )
        return _auth_payload("face", score, FACE_THRESHOLD, passed, "face")

    return _register_payload(
        "face",
        match_factory=lambda: best_face_match(
            face, threshold=0.0, exclude_aadhaar=aadhaar
        ),
        threshold=FACE_DUPLICATE_THRESHOLD,
        has_templates=_has_face_templates(aadhaar),
    )


# ── Fingerprint ─────────────────────────────────────────────────


def _score_fingerprint(mode, voter, aadhaar, fingerprint) -> Dict[str, Any]:
    if not fingerprint:
        return _missing("fingerprint", mode, "Capture a fingerprint first.")

    if mode == "authenticate":
        if not voter or not voter.get("fingerprint_data"):
            return _no_template(
                "fingerprint", mode, FINGERPRINT_THRESHOLD, "fingerprint"
            )
        passed, score = verify_fingerprint(
            voter.get("fingerprint_data"), image_input=fingerprint
        )
        return _auth_payload(
            "fingerprint", score, FINGERPRINT_THRESHOLD, passed, "fingerprint"
        )

    return _register_payload(
        "fingerprint",
        match_factory=lambda: best_fingerprint_match(
            fingerprint, threshold=0.0, exclude_aadhaar=aadhaar
        ),
        threshold=FINGERPRINT_DUPLICATE_THRESHOLD,
        has_templates=_has_fingerprint_templates(aadhaar),
    )


# ── Voice ───────────────────────────────────────────────────────


def _score_voice(mode, voter, aadhaar, voice) -> Dict[str, Any]:
    if not voice:
        return _missing("voice", mode, "Record a voice sample first.")

    if mode == "authenticate":
        if not voter or not voter.get("voice_encoding"):
            # Matches the authentication pipeline: legacy voters without an
            # enrolled voiceprint are not blocked on this modality.
            return _payload(
                "voice",
                "authenticate",
                score=None,
                threshold=VOICE_THRESHOLD,
                passed=True,
                comparison="1:1",
                message=(
                    "This voter has no enrolled voiceprint — voice is not gated "
                    "for this account."
                ),
            )
        passed, score = verify_voice(voter.get("voice_encoding"), voice)
        return _auth_payload("voice", score, VOICE_THRESHOLD, passed, "voiceprint")

    return _register_payload(
        "voice",
        match_factory=lambda: best_voice_match(
            voice, threshold=0.0, exclude_aadhaar=aadhaar
        ),
        threshold=VOICE_DUPLICATE_THRESHOLD,
        has_templates=_has_voice_templates(aadhaar),
    )


# ── Payload builders ────────────────────────────────────────────


def _auth_payload(
    modality: str,
    score: Optional[float],
    threshold: float,
    passed: bool,
    noun: str,
) -> Dict[str, Any]:
    if score is None:
        # Module disabled or legacy voter without a template; nothing to gate.
        return _payload(
            modality,
            "authenticate",
            score=None,
            threshold=threshold,
            passed=True,
            comparison="1:1",
            message=f"{noun.capitalize()} matching is not enabled for this voter.",
        )

    score = round(float(score), 1)
    cleared = bool(passed) and score >= threshold
    if cleared:
        message = f"Matches your enrolled {noun} above the {threshold:g}% gate."
    elif score <= 0:
        message = (
            f"No usable {noun} features detected — re-capture in better "
            "lighting or with a cleaner scan."
        )
    elif score >= threshold:
        message = (
            f"The {noun} match is above the {threshold:g}% score gate, but a "
            "secondary security check failed — capture a fresh sample."
        )
    else:
        message = f"Below the {threshold:g}% gate — try capturing again."

    return _payload(
        modality,
        "authenticate",
        score=score,
        threshold=threshold,
        passed=cleared,
        comparison="1:1",
        message=message,
    )


def _register_payload(
    modality: str,
    *,
    match_factory,
    threshold: float,
    has_templates: bool,
) -> Dict[str, Any]:
    if not has_templates:
        return _payload(
            modality,
            "register",
            score=None,
            threshold=threshold,
            passed=True,
            comparison="1:N",
            message="First enrolment — no enrolled templates to compare against yet.",
        )

    match = match_factory()
    if not match:
        return _payload(
            modality,
            "register",
            score=0.0,
            threshold=threshold,
            passed=True,
            comparison="1:N",
            message="No similarity found against enrolled voters.",
        )

    score = round(float(match.get("score", 0.0)), 1)
    duplicate = score >= threshold
    if duplicate:
        message = (
            f"Matches an existing voter above the {threshold:g}% duplicate "
            "gate — registration will be blocked."
        )
    else:
        message = (
            f"Closest enrolled match is {score:.1f}% — below the "
            f"{threshold:g}% duplicate gate."
        )

    return _payload(
        modality,
        "register",
        score=score,
        threshold=threshold,
        passed=not duplicate,
        comparison="1:N",
        message=message,
        duplicate=_public_match(match) if duplicate else None,
    )


def _public_match(match: Dict[str, Any]) -> Dict[str, Any]:
    """Strips server-only identifiers before a match reaches the browser."""
    return {
        key: value
        for key, value in match.items()
        if key != "raw_aadhaar" and not key.startswith("_")
    }


def _payload(
    modality: str,
    mode: str,
    *,
    score: Optional[float],
    threshold: float,
    passed: bool,
    comparison: str,
    message: str,
    duplicate: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "status": "ok",
        "modality": modality,
        "mode": mode,
        "score": None if score is None else round(float(score), 1),
        "threshold": round(float(threshold), 1),
        "passed": bool(passed),
        "comparison": comparison,
        "message": message,
        "duplicate": duplicate,
    }


def _missing(modality: str, mode: str, message: str) -> Dict[str, Any]:
    return {
        "status": "error",
        "modality": modality,
        "mode": mode,
        "score": None,
        "threshold": None,
        "passed": False,
        "comparison": "1:N" if mode == "register" else "1:1",
        "message": message,
        "duplicate": None,
    }


def _no_template(
    modality: str, mode: str, threshold: float, noun: str
) -> Dict[str, Any]:
    return _payload(
        modality,
        mode,
        score=None,
        threshold=threshold,
        passed=False,
        comparison="1:1",
        message=f"This voter has no enrolled {noun} template to compare against.",
    )


# ── Template presence checks ────────────────────────────────────


def _has_face_templates(exclude_aadhaar: str = "") -> bool:
    from database.db import get_all_voters_face_encodings

    return any(
        voter.get("face_encoding") and not _is_excluded(voter, exclude_aadhaar)
        for voter in get_all_voters_face_encodings()
    )


def _has_fingerprint_templates(exclude_aadhaar: str = "") -> bool:
    from database.db import get_all_voters_fingerprints

    return any(
        voter.get("fingerprint_data") and not _is_excluded(voter, exclude_aadhaar)
        for voter in get_all_voters_fingerprints()
    )


def _has_voice_templates(exclude_aadhaar: str = "") -> bool:
    from database.db import get_all_voters_voice_encodings

    return any(
        voter.get("voice_encoding") and not _is_excluded(voter, exclude_aadhaar)
        for voter in get_all_voters_voice_encodings()
    )


def _is_excluded(voter: Dict[str, Any], exclude_aadhaar: str) -> bool:
    claimed = normalize_aadhaar(exclude_aadhaar)
    stored = normalize_aadhaar(voter.get("aadhaar_number", ""))
    return bool(claimed and stored and claimed == stored)
