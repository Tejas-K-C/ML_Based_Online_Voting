"""Explicit, non-enrolling fingerprint demonstrations for the final-year project."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, jsonify, request

from config import FINGERPRINT_THRESHOLD
from modules.fingerprint_module import (
    FINGERPRINT_DISABLED,
    HARDWARE,
    enroll_fingerprint,
    verify_fingerprint,
)

demo_bp = Blueprint("demo", __name__)


@demo_bp.route("/api/demo/fingerprint-match", methods=["POST"])
def demo_fingerprint_match():
    """Compares only fixed bundled samples; never uses voter or uploaded data."""
    if HARDWARE or FINGERPRINT_DISABLED:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": (
                        "The bundled-image matcher demo requires software "
                        "fingerprint matching to be enabled."
                    ),
                }
            ),
            503,
        )

    data = request.get_json(silent=True) or {}
    scenario = data.get("scenario")
    if scenario not in ("same", "different"):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Choose the 'same' or 'different' sample scenario.",
                }
            ),
            400,
        )

    sample_dir = Path(__file__).resolve().parents[1] / "static" / "fingerprints"
    reference_path = sample_dir / "sample_fp_1.png"
    candidate_path = (
        reference_path
        if scenario == "same"
        else sample_dir / "sample_fp_2.png"
    )
    try:
        reference_image = reference_path.read_bytes()
        candidate_image = candidate_path.read_bytes()
    except OSError as error:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Bundled fingerprint demo samples are unavailable: {error}",
                }
            ),
            500,
        )

    template = enroll_fingerprint(reference_image)
    if template is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Could not extract features from the bundled reference sample.",
                }
            ),
            422,
        )

    matched, score = verify_fingerprint(template, candidate_image)
    if score is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "The software matcher did not return a comparison score.",
                }
            ),
            500,
        )
    return jsonify(
        {
            "status": "success",
            "scenario": scenario,
            "matched": matched,
            "score": score,
            "threshold": FINGERPRINT_THRESHOLD,
            "message": (
                "Bundled test images only. This comparison does not use a live "
                "Mantra scan and does not enroll or modify voter records."
            ),
        }
    )
