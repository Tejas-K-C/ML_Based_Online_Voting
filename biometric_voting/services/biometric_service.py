"""Orchestrates the tri-modal biometric authentication pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import (
    FACE_THRESHOLD,
    FINGERPRINT_THRESHOLD,
    FUSION_THRESHOLD,
    VOICE_THRESHOLD,
)
from modules.face_module import check_duplicate_face_vote, compare_faces
from modules.fingerprint_module import (
    check_duplicate_vote,
    detect_fingerprint_owner,
    verify_fingerprint,
)
from modules.fusion import make_decision
from modules.ml_model import predict_authentication
from modules.voice_module import verify_voice


@dataclass
class BiometricEvaluation:
    face_auth: bool = False
    face_score: float = 0.0
    fp_auth: bool = False
    fp_score: float = 0.0
    voice_auth: bool = False
    voice_score: Optional[float] = None

    impersonating: bool = False
    fingerprint_owner: Optional[Dict[str, Any]] = None
    claimed_aadhaar: str = ""

    has_voted_fp: bool = False
    voted_voter_fp: Optional[Dict[str, Any]] = None
    has_voted_face: bool = False
    voted_voter_face: Optional[Dict[str, Any]] = None

    ml_prediction: bool = False
    ml_confidence: float = 0.0
    fused_score: float = 0.0
    authenticated: bool = False
    reason: str = ""
    failures: List[str] = field(default_factory=list)

    voice_required: bool = False
    voice_provided: bool = False
    face_provided: bool = False

    @property
    def passed(self) -> bool:
        return self.authenticated and not self.failures

    def scores_payload(self) -> Dict[str, Optional[float]]:
        return {
            "face_score": round(self.face_score, 1),
            "voice_score": (
                round(self.voice_score, 1) if self.voice_score is not None else None
            ),
            "fp_score": round(self.fp_score, 1),
            "fused_score": round(self.fused_score, 1),
        }


def evaluate_biometrics(
    voter: Dict[str, Any],
    *,
    face_input,
    fingerprint_input,
    voice_bytes: Optional[bytes],
) -> BiometricEvaluation:
    """Runs face, voice, fingerprint, ML, and fusion checks in sequence for one voter."""
    result = BiometricEvaluation(
        face_provided=face_input is not None,
        voice_provided=bool(voice_bytes),
        claimed_aadhaar=str(voter.get("aadhaar_number", "")),
    )

    # 1. Face Recognition
    _evaluate_face(result, voter, face_input)

    # 2. Voice Recognition
    _evaluate_voice(result, voter, voice_bytes)

    # 3. Fingerprint Recognition
    _evaluate_fingerprint(result, voter, fingerprint_input)

    if result.impersonating:
        result.reason = _impersonation_reason(result)
        return result

    # 4. Multi-Biometric Fusion & Final Decision
    _evaluate_fusion(result)

    result.reason = _build_failure_reason(result)
    return result


def _evaluate_fingerprint(result, voter, fingerprint_input) -> None:
    if not fingerprint_input:
        result.fp_auth = False
        result.fp_score = 0.0
        return

    result.impersonating, result.fingerprint_owner = detect_fingerprint_owner(
        fingerprint_input, voter.get("aadhaar_number", "")
    )
    if result.impersonating:
        result.fp_auth = False
        result.fp_score = 0.0
        return

    result.has_voted_fp, result.voted_voter_fp = check_duplicate_vote(fingerprint_input)
    result.fp_auth, result.fp_score = verify_fingerprint(
        voter.get("fingerprint_data"), image_input=fingerprint_input
    )
    result.fp_score = round(result.fp_score or 0.0, 1)


def _evaluate_face(result, voter, face_input) -> None:
    if face_input:
        result.face_auth, result.face_score, live_embedding = compare_faces(
            voter.get("face_encoding"),
            voter.get("face_snapshot"),
            image_input=face_input,
            return_embedding=True,
        )
        result.face_score = round(result.face_score or 0.0, 1)
        if live_embedding is not None:
            result.has_voted_face, result.voted_voter_face = check_duplicate_face_vote(
                live_embedding,
                claimed_aadhaar=voter.get("aadhaar_number"),
            )
    else:
        result.face_auth = False
        result.face_score = 0.0


def _evaluate_voice(result, voter, voice_bytes) -> None:
    result.voice_required = bool(voter.get("voice_encoding"))
    if not result.voice_required:
        # Legacy voters without an enrolled voice template are not blocked and
        # keep a ``None`` score so fusion ignores the missing modality.
        result.voice_auth = True
        result.voice_score = None
        return

    if voice_bytes:
        result.voice_auth, voice_score = verify_voice(
            voter.get("voice_encoding"), voice_bytes
        )
        result.voice_score = round(voice_score, 1) if voice_score is not None else None
    else:
        result.voice_auth = False
        result.voice_score = 0.0


def _evaluate_fusion(result) -> None:
    result.ml_prediction, result.ml_confidence = predict_authentication(
        result.face_score,
        result.fp_score,
        result.voice_score,
        aadhaar_match=True,
    )
    (
        result.authenticated,
        result.fused_score,
        result.ml_confidence,
        fusion_reason,
    ) = make_decision(
        result.face_score,
        result.fp_score,
        result.voice_score,
        result.ml_prediction,
        result.ml_confidence,
        face_passed=result.face_auth,
        fingerprint_passed=result.fp_auth,
        voice_passed=result.voice_auth if result.voice_required else None,
    )

    if not result.face_provided:
        result.failures.append(
            "Face Capture missing (Click 'Start Camera' and 'Capture Face Snapshot')"
        )
    elif not result.face_auth:
        if result.face_score >= FACE_THRESHOLD:
            result.failures.append(
                "Face security check failed (liveness or snapshot gate)"
            )
        else:
            result.failures.append(
                f"Face Match ({result.face_score}% < {FACE_THRESHOLD}%)"
            )
    elif result.face_score < FACE_THRESHOLD:
        result.failures.append(
            f"Face Match ({result.face_score}% < {FACE_THRESHOLD}%)"
        )

    if result.voice_required and not result.voice_provided:
        result.failures.append(
            "Voice Sample missing (Click microphone and speak verification phrase)"
        )
    elif result.voice_required and (
        not result.voice_auth
        or (
            result.voice_score is not None
            and result.voice_score < VOICE_THRESHOLD
        )
    ):
        result.failures.append(
            f"Voiceprint ({result.voice_score}% < {VOICE_THRESHOLD}%)"
        )

    if not result.fp_auth or result.fp_score < FINGERPRINT_THRESHOLD:
        result.failures.append(
            f"Fingerprint ({result.fp_score}% < {FINGERPRINT_THRESHOLD}%)"
        )

    if result.fused_score < FUSION_THRESHOLD:
        result.failures.append(
            f"Fused Decision Score ({result.fused_score:.1f}% < {FUSION_THRESHOLD}%)"
        )
    elif not result.authenticated and not result.failures:
        result.failures.append(f"Tri-modal decision rejected: {fusion_reason}")


def _impersonation_reason(result: BiometricEvaluation) -> str:
    owner = result.fingerprint_owner or {}
    aadhaar = result.claimed_aadhaar or ""
    masked_claim = f"XXXX-XXXX-{aadhaar[-4:]}" if len(aadhaar) >= 4 else aadhaar
    return (
        "Biometric Security Alert: Duplicate fingerprint detected! The submitted "
        f"fingerprint does not belong to Aadhaar {masked_claim}, but is already "
        f"registered to voter '{owner.get('name')}' "
        f"({owner.get('aadhaar_number')}). Impersonation attempt blocked."
    )


def _build_failure_reason(result: BiometricEvaluation) -> str:
    if not result.failures:
        return result.reason
    return "Biometric Verification Failed: " + "; ".join(result.failures) + ". Access denied."
