"""Mantra MFS110 scanner status and capture endpoints."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Optional

from flask import Blueprint, jsonify, request

from database.db import get_voter_by_aadhaar
from modules.mantra_module import (
    discover_mantra_service,
    generate_mantra_biometric_image,
    get_capture_metrics,
    get_mantra_status,
    parse_rdservice_capture_xml,
)
from routes.helpers import request_data
from services.fingerprint_service import (
    FingerprintCheck,
    check_authentication_fingerprint,
    check_registration_fingerprint,
)

mantra_bp = Blueprint("mantra", __name__)

_PID_OPTIONS = (
    '<PidOptions ver="1.0">'
    '<Opts fCount="1" fType="0" iCount="0" pCount="0" format="0" '
    'pidVer="2.0" timeout="15000" env="P"/>'
    "</PidOptions>"
)
_SCAN_TIMEOUT_MESSAGE = (
    "Optical scan timed out. Place your finger firmly on the Mantra sensor "
    "and try again."
)


@mantra_bp.route("/api/mantra/status")
@mantra_bp.route("/api/mantra-status")
def mantra_status():
    return jsonify(get_mantra_status())


@mantra_bp.route("/api/mantra/process-pid", methods=["POST"])
@mantra_bp.route("/api/mantra-process-pid", methods=["POST"])
def mantra_process_pid():
    data = request_data()
    xml_content = (
        data.get("pid_xml") or data.get("xml") or data.get("pid_data_xml") or ""
    ).strip()
    if not xml_content:
        return jsonify({"status": "error", "message": "No PID XML received."}), 400

    action_type = data.get("action_type", "register")
    finger_id = data.get("finger_id", 1)
    claimed_aadhaar = data.get("claimed_aadhaar")

    success, image_data, message = parse_rdservice_capture_xml(
        xml_content,
        finger_id=finger_id,
        claimed_aadhaar=claimed_aadhaar,
        action_type=action_type,
    )
    if not success or not image_data:
        return jsonify({"status": "error", "message": message}), 400

    nm_points, q_score = get_capture_metrics(xml_content)
    check = _fingerprint_check(
        image_data, action_type, claimed_aadhaar, nm_points, q_score
    )
    if check.is_duplicate_vote:
        return jsonify(check.error_payload()), 400

    return jsonify(
        {
            "status": "success",
            "image_data": image_data,
            "nm_points": nm_points,
            "q_score": q_score,
            "is_duplicate": check.is_duplicate,
            "duplicate_info": check.duplicate_info,
            "message": message,
        }
    )


@mantra_bp.route("/api/voter-genuine-fingerprint/<aadhaar>")
def voter_genuine_fingerprint(aadhaar: str):
    voter = get_voter_by_aadhaar(aadhaar)
    if not voter:
        return (
            jsonify(
                {"status": "error", "message": "Voter not found. Please register first."}
            ),
            404,
        )

    image_data = generate_mantra_biometric_image(
        f"mantra_uidai_voter_{aadhaar}_finger_1",
        finger_id=1,
        nm_points=55,
        q_score=85,
    )
    return jsonify(
        {
            "status": "success",
            "image_data": image_data,
            "message": f"Genuine registered thumb print loaded for '{voter['name']}'.",
        }
    )


@mantra_bp.route("/api/mantra/capture", methods=["POST"])
@mantra_bp.route("/api/mantra-capture", methods=["POST"])
def mantra_backend_capture():
    data = request_data()
    action_type = data.get("action_type", "register")
    finger_id = data.get("finger_id", 1)
    claimed_aadhaar = data.get("claimed_aadhaar")

    running, port, service_type, _ = discover_mantra_service()
    if not running:
        status = get_mantra_status()
        return (
            jsonify(
                {
                    "status": "error",
                    "message": status["message"],
                    "driver_download_info": status.get("driver_download_info"),
                }
            ),
            400,
        )

    try:
        if service_type == "rd":
            return _capture_from_rd_service(
                port, finger_id, claimed_aadhaar, action_type
            )
        if service_type == "client":
            return _capture_from_client_service(
                port, action_type, claimed_aadhaar
            )
        return jsonify({"status": "error", "message": "Unknown Mantra service."}), 500
    except Exception as error:
        return jsonify(
            {"status": "error", "message": f"Mantra capture error: {error}"}
        ), 500


def _capture_from_rd_service(port, finger_id, claimed_aadhaar, action_type):
    request_object = urllib.request.Request(
        f"http://127.0.0.1:{port}/rd/capture",
        data=_PID_OPTIONS.encode("utf-8"),
        headers={"Content-Type": "text/xml"},
        method="CAPTURE",
    )
    try:
        with urllib.request.urlopen(request_object, timeout=18) as response:
            xml_output = response.read().decode("utf-8", errors="ignore")
    except (TimeoutError, urllib.error.URLError):
        return jsonify({"status": "error", "message": _SCAN_TIMEOUT_MESSAGE}), 400

    success, image_data, message = parse_rdservice_capture_xml(
        xml_output,
        finger_id=finger_id,
        claimed_aadhaar=claimed_aadhaar,
        action_type=action_type,
    )
    if not success or not image_data:
        return jsonify({"status": "error", "message": message}), 400

    nm_points, q_score = get_capture_metrics(xml_output)
    check = _fingerprint_check(
        image_data, action_type, claimed_aadhaar, nm_points, q_score
    )
    if check.is_duplicate_vote:
        return jsonify(check.error_payload()), 400

    return jsonify(
        {
            "status": "success",
            "image_data": image_data,
            "nm_points": nm_points,
            "q_score": q_score,
            "is_duplicate": check.is_duplicate,
            "duplicate_info": check.duplicate_info,
            "message": message,
        }
    )


def _capture_from_client_service(port, action_type, claimed_aadhaar):
    payload = json.dumps({"Quality": 60, "TimeOut": 15}).encode("utf-8")
    request_object = urllib.request.Request(
        f"http://127.0.0.1:{port}/mfs100/capture",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request_object, timeout=18) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (TimeoutError, urllib.error.URLError):
        return jsonify({"status": "error", "message": _SCAN_TIMEOUT_MESSAGE}), 400

    bitmap = result.get("BitmapData")
    if str(result.get("ErrorCode", "")) != "0" or not bitmap:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Mantra error: {result.get('ErrorDescription', 'Capture failed')}",
                }
            ),
            400,
        )

    image_data = (
        bitmap
        if bitmap.startswith("data:image/")
        else f"data:image/bmp;base64,{bitmap}"
    )
    check = _fingerprint_check(image_data, action_type, claimed_aadhaar, None, None)
    if check.is_duplicate_vote:
        return jsonify(check.error_payload()), 400

    return jsonify(
        {
            "status": "success",
            "image_data": image_data,
            "is_duplicate": check.is_duplicate,
            "duplicate_info": check.duplicate_info,
            "message": "Fingerprint captured successfully from Mantra scanner!",
        }
    )


def _fingerprint_check(
    image_data: str,
    action_type: str,
    claimed_aadhaar: Optional[str],
    nm_points: Optional[int],
    q_score: Optional[float],
):
    """Runs the shared registration or authentication fingerprint workflow."""
    if action_type == "register":
        return check_registration_fingerprint(
            image_data, nm_points=nm_points, q_score=q_score
        )
    if action_type == "authenticate" and claimed_aadhaar:
        return check_authentication_fingerprint(image_data, claimed_aadhaar)
    return FingerprintCheck()
