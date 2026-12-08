"""Central application configuration.

Values are sourced from environment variables (optionally loaded from a local
``.env`` file) so that credentials and deployment-specific settings never need
to be committed to source control. Module-level aliases are kept for backwards
compatibility with existing imports such as ``from config import FACE_THRESHOLD``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_FILE = os.path.join(BASE_DIR, ".env")


def _load_env_file(path: str) -> None:
    """Minimal .env loader that never overrides real environment variables."""
    if not os.path.isfile(path):
        return

    with open(path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value


_load_env_file(_ENV_FILE)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = _env(name)
    if not value:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    raw = _env(name)
    if not raw:
        return default
    return tuple(item.strip() for item in raw.split("|") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of all runtime settings."""

    # Flask
    secret_key: str = _env("SECRET_KEY", "dev-only-change-me")
    host: str = _env("HOST", "0.0.0.0")
    port: int = _env_int("PORT", 5000)
    debug: bool = _env_bool("FLASK_DEBUG", False)

    # Database
    db_host: str = _env("DB_HOST", "localhost")
    db_port: int = _env_int("DB_PORT", 3306)
    db_user: str = _env("DB_USER", "root")
    db_password: str = _env("DB_PASSWORD", "")
    db_name: str = _env("DB_NAME", "biometric_voting")

    # Paths
    base_dir: str = BASE_DIR
    dataset_dir: str = os.path.join(BASE_DIR, "datasets")
    model_path: str = os.path.join(BASE_DIR, "models", "rf_model.pkl")

    # Authentication thresholds (percentages)
    face_threshold: float = _env_float("FACE_THRESHOLD", 60)
    snapshot_gate_threshold: float = _env_float("SNAPSHOT_GATE_THRESHOLD", 65)
    fingerprint_threshold: float = _env_float("FINGERPRINT_THRESHOLD", 50)
    voice_threshold: float = _env_float("VOICE_THRESHOLD", 50)
    fusion_threshold: float = _env_float("FUSION_THRESHOLD", 60)
    ml_confidence_min: float = _env_float("ML_CONFIDENCE_MIN", 0.50)
    fingerprint_duplicate_threshold: float = _env_float("FINGERPRINT_DUPLICATE_THRESHOLD", 55)
    voice_duplicate_threshold: float = _env_float("VOICE_DUPLICATE_THRESHOLD", 70)
    # Face duplicate detection is a 1:N problem, so it needs its own gate. It is
    # deliberately stricter than the 1:1 authentication threshold.
    face_duplicate_threshold: float = _env_float("FACE_DUPLICATE_THRESHOLD", 65)

    # Biometrics
    face_samples_needed: int = _env_int("FACE_SAMPLES_NEEDED", 5)
    # Enrolment quality gate. These are deliberately conservative; they reject
    # tiny, blurry, or badly lit crops before they become a voter template.
    face_min_face_size: int = _env_int("FACE_MIN_FACE_SIZE", 80)
    face_min_sharpness: float = _env_float("FACE_MIN_SHARPNESS", 40.0)
    face_min_brightness: float = _env_float("FACE_MIN_BRIGHTNESS", 35.0)
    face_max_brightness: float = _env_float("FACE_MAX_BRIGHTNESS", 225.0)
    # Minimum cosine similarity between multiple frames in one enrolment.
    face_frame_consistency: float = _env_float("FACE_FRAME_CONSISTENCY", 0.30)
    # The Haar fallback is a development convenience, not a production face
    # recogniser. Disable it by default and require InsightFace in production.
    face_allow_haar_fallback: bool = _env_bool("FACE_ALLOW_HAAR_FALLBACK", False)
    face_liveness_min_variance: float = _env_float("FACE_LIVENESS_MIN_VARIANCE", 1.5)
    face_webcam_min_consistency: float = _env_float("FACE_WEBCAM_MIN_CONSISTENCY", 60)
    fingerprint_hardware: bool = _env_bool("FINGERPRINT_HARDWARE", False)
    fingerprint_serial_port: str = _env("FINGERPRINT_SERIAL_PORT", "/dev/ttyUSB0")

    # Fingerprint enrolment quality gate. A blank platen, sensor noise, or a
    # smeared scan can produce SIFT keypoints, so enrolment also checks ridge
    # contrast and local orientation coherence before storing a template.
    fingerprint_min_size: int = _env_int("FINGERPRINT_MIN_SIZE", 100)
    fingerprint_min_contrast: float = _env_float("FINGERPRINT_MIN_CONTRAST", 20.0)
    fingerprint_min_descriptors: int = _env_int("FINGERPRINT_MIN_DESCRIPTORS", 25)
    fingerprint_min_coherence: float = _env_float("FINGERPRINT_MIN_COHERENCE", 0.45)
    # Minimum RANSAC inliers (geometric evidence) before a comparison may pass.
    fingerprint_min_auth_inliers: int = _env_int("FINGERPRINT_MIN_AUTH_INLIERS", 12)

    # Keep a minimum duration to give the speaker encoder enough speech.
    voice_min_seconds: float = _env_float("VOICE_MIN_SECONDS", 0.6)
    voice_model_cache_dir: str = _env(
        "VOICE_MODEL_CACHE_DIR", os.path.join(BASE_DIR, "models", "ecapa_tdnn")
    )

    # Mantra MFS110 capture quality gates (values reported by the RD Service)
    mantra_min_quality_score: float = _env_float("MANTRA_MIN_QUALITY_SCORE", 50)
    mantra_min_minutiae: int = _env_int("MANTRA_MIN_MINUTIAE", 20)
    mantra_allow_rd_fallback: bool = _env_bool("MANTRA_ALLOW_RD_FALLBACK", True)

    # Voting
    candidates: Tuple[str, ...] = _env_list(
        "CANDIDATES",
        (
            "Candidate A - Party X",
            "Candidate B - Party Y",
            "Candidate C - Party Z",
            "NOTA (None of the Above)",
        ),
    )

    # SMTP / email notifications
    smtp_server: str = _env("SMTP_SERVER", "smtp.gmail.com")
    smtp_port: int = _env_int("SMTP_PORT", 587)
    smtp_user: str = _env("SMTP_USER", "")
    smtp_password: str = _env("SMTP_PASSWORD", "")
    smtp_sender: str = _env("SMTP_SENDER", "SecureVote Admin <no-reply@securevote.local>")
    smtp_timeout: int = _env_int("SMTP_TIMEOUT", 12)

    # OTP / two-factor authentication
    otp_registration_enabled: bool = _env_bool("OTP_REGISTRATION_ENABLED", True)
    otp_authentication_enabled: bool = _env_bool("OTP_AUTHENTICATION_ENABLED", True)
    otp_expiry_seconds: int = _env_int("OTP_EXPIRY_SECONDS", 300)
    otp_max_attempts: int = _env_int("OTP_MAX_ATTEMPTS", 5)

    # Mobile fingerprint sync
    mobile_session_ttl: int = _env_int("MOBILE_SESSION_TTL", 600)
    enable_tunnel: bool = _env_bool("ENABLE_TUNNEL", True)

    # Derived paths
    face_dir: str = field(init=False)
    fingerprint_dir: str = field(init=False)
    voice_dir: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "face_dir", os.path.join(self.dataset_dir, "faces"))
        object.__setattr__(
            self, "fingerprint_dir", os.path.join(self.dataset_dir, "fingerprints")
        )
        object.__setattr__(self, "voice_dir", os.path.join(self.dataset_dir, "voices"))


settings = Settings()

# ── Backwards-compatible module-level aliases ──────────────────────────────
SECRET_KEY = settings.secret_key
HOST = settings.host
PORT = settings.port
DEBUG = settings.debug

DB_CONFIG = {
    "host": settings.db_host,
    "port": settings.db_port,
    "user": settings.db_user,
    "password": settings.db_password,
    "database": settings.db_name,
}

DATASET_DIR = settings.dataset_dir
FACE_DIR = settings.face_dir
FINGERPRINT_DIR = settings.fingerprint_dir
VOICE_DIR = settings.voice_dir
MODEL_PATH = settings.model_path

FACE_THRESHOLD = settings.face_threshold
SNAPSHOT_GATE_THRESHOLD = settings.snapshot_gate_threshold
FINGERPRINT_THRESHOLD = settings.fingerprint_threshold
VOICE_THRESHOLD = settings.voice_threshold
FUSION_THRESHOLD = settings.fusion_threshold
ML_CONFIDENCE_MIN = settings.ml_confidence_min
FINGERPRINT_DUPLICATE_THRESHOLD = settings.fingerprint_duplicate_threshold
VOICE_DUPLICATE_THRESHOLD = settings.voice_duplicate_threshold
FINGERPRINT_MIN_SIZE = settings.fingerprint_min_size
FINGERPRINT_MIN_CONTRAST = settings.fingerprint_min_contrast
FINGERPRINT_MIN_DESCRIPTORS = settings.fingerprint_min_descriptors
FINGERPRINT_MIN_COHERENCE = settings.fingerprint_min_coherence
FINGERPRINT_MIN_AUTH_INLIERS = settings.fingerprint_min_auth_inliers
VOICE_MIN_SECONDS = settings.voice_min_seconds
VOICE_MODEL_CACHE_DIR = settings.voice_model_cache_dir
FACE_DUPLICATE_THRESHOLD = settings.face_duplicate_threshold

FACE_SAMPLES_NEEDED = settings.face_samples_needed
FACE_MIN_FACE_SIZE = settings.face_min_face_size
FACE_MIN_SHARPNESS = settings.face_min_sharpness
FACE_MIN_BRIGHTNESS = settings.face_min_brightness
FACE_MAX_BRIGHTNESS = settings.face_max_brightness
FACE_FRAME_CONSISTENCY = settings.face_frame_consistency
FACE_ALLOW_HAAR_FALLBACK = settings.face_allow_haar_fallback
FACE_LIVENESS_MIN_VARIANCE = settings.face_liveness_min_variance
FACE_WEBCAM_MIN_CONSISTENCY = settings.face_webcam_min_consistency

MANTRA_MIN_QUALITY_SCORE = settings.mantra_min_quality_score
MANTRA_MIN_MINUTIAE = settings.mantra_min_minutiae
MANTRA_ALLOW_RD_FALLBACK = settings.mantra_allow_rd_fallback

CANDIDATES = list(settings.candidates)

SMTP_SERVER = settings.smtp_server
SMTP_PORT = settings.smtp_port
SMTP_USER = settings.smtp_user
SMTP_PASSWORD = settings.smtp_password
SMTP_SENDER = settings.smtp_sender

OTP_REGISTRATION_ENABLED = settings.otp_registration_enabled
OTP_AUTHENTICATION_ENABLED = settings.otp_authentication_enabled
OTP_EXPIRY_SECONDS = settings.otp_expiry_seconds
OTP_MAX_ATTEMPTS = settings.otp_max_attempts
