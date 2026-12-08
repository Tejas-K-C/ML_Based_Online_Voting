"""Shared helpers for Flask route modules."""

from __future__ import annotations

from typing import Optional

from flask import request

from modules.mobile_sessions import mobile_fp_sessions

_FINGERPRINT_FORM_KEYS = (
    "fingerprint_image",
    "fingerprint",
    "fingerprint_data",
    "fingerprint_image_data",
)


def request_data():
    """Returns JSON data when present, otherwise the submitted form."""
    return request.get_json(silent=True) or request.form


def fingerprint_input():
    """Extracts a fingerprint from an upload, form field, or mobile session."""
    upload = request.files.get("fingerprint_image") or request.files.get("fingerprint")
    if upload and getattr(upload, "filename", "").strip():
        raw = upload.read()
        if raw:
            return raw

    for key in _FINGERPRINT_FORM_KEYS:
        value = request.form.get(key)
        if value and value.strip():
            return value.strip()

    session_id = request.form.get("mobile_session_id")
    if session_id:
        session_data = mobile_fp_sessions.get(session_id)
        if session_data:
            return session_data.get("image_data")

    return None


def dual_fingerprint_input():
    """Extracts Thumb and Index fingerprints from uploads or form fields."""
    thumb = request.form.get("fingerprint_thumb_data") or request.form.get("thumb_image")
    index = request.form.get("fingerprint_index_data") or request.form.get("index_image")
    if not thumb and request.files.get("fingerprint_thumb"):
        raw = request.files.get("fingerprint_thumb").read()
        if raw:
            thumb = raw
    if not index and request.files.get("fingerprint_index"):
        raw = request.files.get("fingerprint_index").read()
        if raw:
            index = raw
    return thumb, index


def face_input():
    """Extracts a face image from an upload or the base64 form field."""
    upload = request.files.get("face_image")
    if upload and getattr(upload, "filename", "").strip():
        raw = upload.read()
        if raw:
            return raw

    value = request.form.get("face_image_data")
    return value.strip() if value and value.strip() else None


def voice_bytes() -> Optional[bytes]:
    upload = request.files.get("voice_audio")
    if upload and getattr(upload, "filename", ""):
        return upload.read()
    return None


def aadhaar_validation_error(aadhaar: str) -> Optional[str]:
    """Returns a user-facing error message for an invalid Aadhaar, else ``None``."""
    if not aadhaar or len(aadhaar) != 12 or not aadhaar.isdigit():
        return "Please enter a valid 12-digit Aadhaar number."
    if aadhaar[0] in ("0", "1"):
        return "Invalid Aadhaar number — cannot start with 0 or 1."
    return None
