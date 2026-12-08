"""Live per-modality biometric scoring endpoint.

The register and authenticate pages call this after every capture so each card
can show a match percentage immediately, instead of waiting for the full
tri-modal submission.
"""

from __future__ import annotations

import traceback

from flask import Blueprint, jsonify, request

from database.db import get_voter_by_aadhaar
from modules.voice_module import VoiceModelUnavailable
from routes.helpers import (
    aadhaar_validation_error,
    face_input,
    fingerprint_input,
    voice_bytes,
)
from services.scoring_service import MODALITIES, MODES, score_modality

scoring_bp = Blueprint("scoring", __name__)


@scoring_bp.route("/api/biometric/score", methods=["POST"])
def score_biometric():
    modality = (request.form.get("modality") or "").strip().lower()
    mode = (request.form.get("mode") or "authenticate").strip().lower()
    aadhaar = (request.form.get("aadhaar") or "").strip()

    if modality not in MODALITIES:
        return (
            jsonify({"status": "error", "message": "Unknown biometric modality."}),
            400,
        )
    if mode not in MODES:
        return jsonify({"status": "error", "message": "Unknown scoring mode."}), 400

    voter = None
    if mode == "authenticate":
        error = aadhaar_validation_error(aadhaar)
        if error:
            return jsonify({"status": "error", "message": error}), 400
        voter = get_voter_by_aadhaar(aadhaar)
        if not voter:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": (
                            "Voter not found in the system. Please register first."
                        ),
                    }
                ),
                404,
            )

    try:
        payload = score_modality(
            modality,
            mode=mode,
            voter=voter,
            aadhaar=aadhaar,
            face=face_input(),
            fingerprint=fingerprint_input(),
            voice=voice_bytes(),
        )
    except VoiceModelUnavailable as error:
        return (
            jsonify(
                {
                    "status": "error",
                    "modality": modality,
                    "mode": mode,
                    "message": str(error),
                }
            ),
            503,
        )
    except Exception:  # pragma: no cover - defensive boundary
        traceback.print_exc()
        return (
            jsonify(
                {
                    "status": "error",
                    "modality": modality,
                    "mode": mode,
                    "message": "Could not score this capture. Please try again.",
                }
            ),
            500,
        )

    status_code = 200 if payload.get("status") == "ok" else 400
    return jsonify(payload), status_code
