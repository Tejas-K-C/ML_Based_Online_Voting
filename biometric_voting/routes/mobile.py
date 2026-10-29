"""Mobile-to-laptop fingerprint synchronisation endpoints."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from flask import Blueprint, jsonify, render_template, request

from config import PORT
from modules.fingerprint_module import check_duplicate_vote, detect_fingerprint_owner
from modules.mobile_sessions import mobile_fp_sessions
from modules.network import get_local_ip, get_public_tunnel_url
from services.fingerprint_service import check_registration_fingerprint

mobile_bp = Blueprint("mobile", __name__)


@mobile_bp.route("/mobile-fp/<session_id>")
def mobile_fp_view(session_id: str):
    action_type = request.args.get("action", "verify")
    return render_template(
        "mobile_fp.html", session_id=session_id, action_type=action_type
    )


@mobile_bp.route("/api/server-info")
def server_info():
    host = get_local_ip()
    local_url = f"http://{host}:{PORT}"
    tunnel_url = get_public_tunnel_url()
    return jsonify(
        {
            "host": host,
            "port": PORT,
            "base_url": tunnel_url or local_url,
            "is_public_tunnel": bool(tunnel_url),
            "local_url": local_url,
        }
    )


@mobile_bp.route("/api/mobile-fp-submit/<session_id>", methods=["POST"])
def mobile_fp_submit(session_id: str):
    data = request.get_json(silent=True) or {}
    image_data = data.get("image_data")
    if not image_data:
        return (
            jsonify({"status": "error", "message": "No fingerprint data received."}),
            400,
        )

    action_type = data.get("action_type", "register")
    claimed_aadhaar = data.get("claimed_aadhaar")

    has_voted, voted_voter = check_duplicate_vote(image_data)
    if has_voted:
        return jsonify(
            {
                "status": "error",
                "is_duplicate": True,
                "is_duplicate_vote": True,
                "message": (
                    "Duplicate voting blocked! This fingerprint has already been "
                    f"used to cast a vote by '{voted_voter['name']}'."
                ),
            }
        )

    is_duplicate, duplicate_info = _check_duplicate(
        image_data, action_type, claimed_aadhaar
    )

    mobile_fp_sessions.put(
        session_id,
        {
            "status": "ready",
            "image_data": image_data,
            "timestamp": time.time(),
            "device": data.get("device", "Mobile Phone"),
            "source": data.get("source", "Mobile Biometric Sensor"),
            "action_type": action_type,
            "is_duplicate": is_duplicate,
            "duplicate_info": duplicate_info,
        },
    )

    return jsonify(
        {
            "status": "success",
            "message": "Fingerprint successfully synced to voting terminal!",
            "is_duplicate": is_duplicate,
            "duplicate_info": duplicate_info,
        }
    )


def _check_duplicate(
    image_data: str, action_type: str, claimed_aadhaar: Optional[str]
) -> tuple[bool, Optional[Dict[str, Any]]]:
    if action_type == "register":
        check = check_registration_fingerprint(image_data)
        return check.is_duplicate, check.duplicate_info

    if action_type == "authenticate" and claimed_aadhaar:
        return detect_fingerprint_owner(image_data, claimed_aadhaar)

    return False, None


@mobile_bp.route("/api/mobile-fp-status/<session_id>")
def mobile_fp_status(session_id: str):
    session_data = mobile_fp_sessions.get(session_id)
    if not session_data:
        return jsonify({"synced": False, "status": "waiting"})

    return jsonify(
        {
            "synced": True,
            "status": session_data.get("status", "ready"),
            "image_data": session_data.get("image_data"),
            "device": session_data.get("device", "Mobile Phone"),
            "source": session_data.get("source", "Mobile Sensor"),
            "is_duplicate": session_data.get("is_duplicate", False),
            "duplicate_info": session_data.get("duplicate_info"),
        }
    )
