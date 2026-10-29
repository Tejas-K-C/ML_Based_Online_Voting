"""In-memory OTP lifecycle management for email verification and 2FA."""

from __future__ import annotations

import hmac
import secrets
import threading
import time
from typing import Any, Dict, Tuple

from config import OTP_MAX_ATTEMPTS

_DEFAULT_MAX_ATTEMPTS = OTP_MAX_ATTEMPTS
_store: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()


def mask_email(email: str) -> str:
    """Masks an email for display, e.g. ``tejaskumar7519@gmail.com`` -> ``te***19@gmail.com``."""
    if not email or "@" not in email:
        return email or ""

    user, domain = email.split("@", 1)
    if len(user) <= 2:
        masked_user = f"{user[:1]}***"
    elif len(user) <= 4:
        masked_user = f"{user[:1]}***{user[-1]}"
    else:
        masked_user = f"{user[:2]}***{user[-2:]}"
    return f"{masked_user}@{domain}"


def generate_numeric_otp(length: int = 6) -> str:
    """Generates a cryptographically secure numeric OTP."""
    lower = 10 ** (length - 1)
    upper = (10 ** length) - 1
    return str(secrets.randbelow(upper - lower + 1) + lower)


def _store_key(identifier: str, purpose: str) -> str:
    return f"{purpose.strip().lower()}:{identifier.strip().lower()}"


def _purge_expired(now: float) -> None:
    expired = [
        key for key, record in _store.items() if now > record["expires_at"]
    ]
    for key in expired:
        _store.pop(key, None)


def create_otp(identifier: str, purpose: str = "auth", expiry_seconds: int = 300) -> str:
    """Creates and stores a fresh OTP, returning the 6-digit code."""
    code = generate_numeric_otp(6)
    now = time.time()
    key = _store_key(identifier, purpose)

    with _lock:
        _purge_expired(now)
        _store[key] = {
            "code": code,
            "created_at": now,
            "expires_at": now + expiry_seconds,
            "attempts": 0,
            "verified": False,
        }

    print(
        f"[OTP SYSTEM] Generated {purpose.upper()} OTP for '{identifier}': "
        f"{code} (valid for {expiry_seconds}s)"
    )
    return code


def verify_otp(
    identifier: str,
    code: str,
    purpose: str = "auth",
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
) -> Tuple[bool, str]:
    """Verifies an OTP -> ``(success, message)``."""
    key = _store_key(identifier, purpose)
    now = time.time()

    with _lock:
        record = _store.get(key)
        if not record:
            return False, (
                "No OTP request found or it has already expired. "
                "Please request a new OTP."
            )

        if now > record["expires_at"]:
            _store.pop(key, None)
            return False, "This OTP has expired. Please request a new one."

        if record["attempts"] >= max_attempts:
            _store.pop(key, None)
            return False, (
                "Too many failed attempts. For security, please request a fresh OTP."
            )

        submitted = str(code).strip().replace(" ", "")
        if not hmac.compare_digest(submitted, str(record["code"])):
            record["attempts"] += 1
            remaining = max_attempts - record["attempts"]
            return False, f"Incorrect OTP code. {remaining} attempt(s) remaining."

        record["verified"] = True

    print(f"[OTP SYSTEM] Successfully verified {purpose.upper()} OTP for '{identifier}'.")
    return True, "OTP verified successfully."


def is_verified(identifier: str, purpose: str = "auth") -> bool:
    """Returns whether the identifier is currently verified for the purpose."""
    key = _store_key(identifier, purpose)
    now = time.time()

    with _lock:
        record = _store.get(key)
        if not record:
            return False
        if now > record["expires_at"]:
            _store.pop(key, None)
            return False
        return bool(record.get("verified"))


def clear_otp(identifier: str, purpose: str = "auth") -> None:
    """Removes the stored OTP record."""
    with _lock:
        _store.pop(_store_key(identifier, purpose), None)
