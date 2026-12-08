"""Reusable fingerprint workflows shared by the HTTP routes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from modules.fingerprint_module import (
    check_duplicate_fingerprint,
    check_duplicate_vote,
    detect_fingerprint_owner,
    enroll_fingerprint,
)


@dataclass
class FingerprintCheck:
    """Outcome of a registration or authentication fingerprint check."""

    template: Optional[bytes] = None
    is_duplicate: bool = False
    is_duplicate_vote: bool = False
    duplicate_info: Optional[Dict[str, Any]] = None
    message: Optional[str] = None

    @property
    def blocked(self) -> bool:
        return self.is_duplicate or self.is_duplicate_vote

    def error_payload(self) -> Dict[str, Any]:
        return {
            "status": "error",
            "is_duplicate": self.is_duplicate,
            "is_duplicate_vote": self.is_duplicate_vote,
            "duplicate_info": self.duplicate_info,
            "message": self.message,
        }


def check_registration_fingerprint(
    image_input=None,
    nm_points=None,
    q_score=None,
    thumb_input=None,
    index_input=None,
) -> FingerprintCheck:
    """Enrols a fingerprint (single or dual-finger) and checks it against existing registrations."""
    if thumb_input or index_input:
        template = enroll_fingerprint(
            thumb_input=thumb_input,
            index_input=index_input,
            nm_points=nm_points,
            q_score=q_score,
        )
    else:
        template = enroll_fingerprint(
            image_input=image_input, nm_points=nm_points, q_score=q_score
        )

    if template is None:
        return FingerprintCheck(
            message="Fingerprint enrolment failed. Please provide a fingerprint scan or image."
        )

    is_duplicate, duplicate_info = check_duplicate_fingerprint(template)
    if is_duplicate:
        return FingerprintCheck(
            template=template,
            is_duplicate=True,
            duplicate_info=duplicate_info,
            message=(
                "Biometric duplicate detected! This fingerprint is already registered "
                f"under '{duplicate_info['name']}' "
                f"(Aadhaar: {duplicate_info['aadhaar_number']})."
            ),
        )

    return FingerprintCheck(template=template)


def check_fingerprint_duplicate(
    image_input, claimed_aadhaar: Optional[str] = None
) -> tuple[bool, Optional[Dict[str, Any]]]:
    """Checks a supplied print for impersonation or prior registration.

    Mirrors the legacy ``/api/check-fingerprint-duplicate`` endpoint: when the
    claimant's Aadhaar is known only impersonation is checked, otherwise the
    print is enrolled and compared against every registered voter.
    """
    if claimed_aadhaar:
        return detect_fingerprint_owner(image_input, claimed_aadhaar)

    template = enroll_fingerprint(image_input=image_input)
    return check_duplicate_fingerprint(template)


def check_authentication_fingerprint(
    image_input, claimed_aadhaar: str
) -> FingerprintCheck:
    """Checks for duplicate voting and impersonation during authentication."""
    has_voted, voted_voter = check_duplicate_vote(image_input)
    if has_voted:
        return FingerprintCheck(
            is_duplicate=True,
            is_duplicate_vote=True,
            duplicate_info=voted_voter,
            message=(
                "Duplicate voting blocked! This fingerprint has already been used to "
                f"cast a vote by '{voted_voter['name']}'."
            ),
        )

    is_impersonating, owner_info = detect_fingerprint_owner(
        image_input, claimed_aadhaar
    )
    if is_impersonating:
        return FingerprintCheck(
            is_duplicate=True,
            duplicate_info=owner_info,
            message=(
                "Biometric Security Alert: Fingerprint belongs to voter "
                f"'{owner_info['name']}' ({owner_info['aadhaar_number']}). "
                "Impersonation blocked."
            ),
        )

    return FingerprintCheck()
