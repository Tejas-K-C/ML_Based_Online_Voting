"""Voter authentication: biometric verification, 2FA OTP, and session setup."""

from __future__ import annotations

from flask import Blueprint, jsonify, render_template, request, session, url_for

from config import OTP_AUTHENTICATION_ENABLED, OTP_EXPIRY_SECONDS
from database.db import get_voter_by_aadhaar, log_attempt
from modules.email_module import (
    send_authentication_confirmation_email,
    send_authentication_otp_email,
)
from modules.otp_manager import clear_otp, create_otp, mask_email, verify_otp
from modules.voice_module import VoiceModelUnavailable

try:
    from modules.sms_module import mask_phone, send_mobile_otp
except Exception:
    def mask_phone(phone: str) -> str:
        s = str(phone or "").strip()
        return f"******{s[-4:]}" if len(s) >= 4 else s

    def send_mobile_otp(phone: str, voter_name: str, otp_code: str, expiry_minutes: int = 5):
        print(f"[SMS DISPATCH] Mobile OTP for {voter_name} ({phone}): {otp_code}")
        return True, "SMS logged to console."
from routes.helpers import (
    aadhaar_validation_error,
    face_input,
    fingerprint_input,
    request_data,
    voice_bytes,
)
from services.biometric_service import evaluate_biometrics

authentication_bp = Blueprint("authentication", __name__)


@authentication_bp.route("/authenticate", methods=["GET", "POST"])
def authenticate():
    if request.method == "GET":
        return render_template("authenticate.html")

    try:
        aadhaar = request.form.get("aadhaar", "").strip()
        error = aadhaar_validation_error(aadhaar)
        if error:
            return jsonify({"status": "error", "message": error})

        voter = get_voter_by_aadhaar(aadhaar)
        if not voter:
            return jsonify(
                {
                    "status": "error",
                    "message": "Voter not found in the system. Please register first.",
                }
            )

        if voter.get("has_voted"):
            return jsonify(
                {
                    "status": "error",
                    "is_duplicate": True,
                    "is_duplicate_vote": True,
                    "message": (
                        f"Duplicate voting blocked! Voter '{voter['name']}' has already "
                        "cast their vote in this election. Voting twice is strictly "
                        "prohibited."
                    ),
                }
            )

        face_in = face_input()
        voice_in = voice_bytes()
        fp_input = fingerprint_input()
        if fp_input is None:
            return jsonify(
                {
                    "status": "error",
                    "message": (
                        "Fingerprint required: Please capture or provide your "
                        "fingerprint before authenticating."
                    ),
                }
            )

        try:
            evaluation = evaluate_biometrics(
                voter,
                face_input=face_in,
                voice_bytes=voice_in,
                fingerprint_input=fp_input,
            )
        except VoiceModelUnavailable as error:
            return jsonify({"status": "error", "message": str(error)}), 503

        scores = evaluation.scores_payload()
        fused_display = scores["fused_score"]
        ml_conf = evaluation.ml_confidence

        if evaluation.impersonating:
            log_attempt(aadhaar, 0.0, 0.0, 0.0, 0.0, "fail")
            return jsonify(
                {
                    "status": "error",
                    "message": evaluation.reason,
                    "face_score": scores["face_score"],
                    "voice_score": scores["voice_score"],
                    "fp_score": 0.0,
                    "fused_score": 0.0,
                }
            )

        duplicate_payload = _duplicate_vote_payload(evaluation, aadhaar, scores)
        if duplicate_payload is not None:
            log_attempt(
                aadhaar,
                scores["face_score"],
                scores["fp_score"],
                fused_display,
                ml_conf,
                "fail",
                voice_score=scores["voice_score"],
            )
            return duplicate_payload

        log_attempt(
            aadhaar,
            scores["face_score"],
            scores["fp_score"],
            fused_display,
            ml_conf,
            "pass" if evaluation.passed else "fail",
            voice_score=scores["voice_score"],
        )

        if evaluation.failures:
            return jsonify(
                {
                    "status": "error",
                    "message": evaluation.reason,
                    **scores,
                    "ml_conf": round(ml_conf * 100, 1),
                }
            )

        if OTP_AUTHENTICATION_ENABLED and (voter.get("email") or voter.get("phone_number")):
            otp_code = create_otp(
                aadhaar, purpose="auth", expiry_seconds=OTP_EXPIRY_SECONDS
            )
            email_sent = False
            if voter.get("email"):
                email_sent, _ = send_authentication_otp_email(
                    voter["email"],
                    voter["name"],
                    otp_code,
                    expiry_minutes=OTP_EXPIRY_SECONDS // 60,
                )

            # Mobile Phone SMS Dispatch
            voter_phone = voter.get("phone_number") or ""
            sms_sent = False
            masked_phone = None
            if voter_phone:
                try:
                    sms_sent, _ = send_mobile_otp(
                        voter_phone,
                        voter["name"],
                        otp_code,
                        expiry_minutes=OTP_EXPIRY_SECONDS // 60,
                    )
                    masked_phone = mask_phone(voter_phone)
                except Exception as sms_err:
                    print(f"[SMS WARNING] SMS dispatch error: {sms_err}")

            masked_email = mask_email(voter["email"]) if voter.get("email") else ""
            dispatch_targets = []
            if masked_email:
                dispatch_targets.append(f"Email ({masked_email})")
            if masked_phone:
                dispatch_targets.append(f"Mobile SMS ({masked_phone})")

            return jsonify(
                {
                    "status": "otp_required",
                    "message": (
                        "Biometrics verified! For 2-Factor Authentication, a 6-digit "
                        f"OTP has been sent to your {' and '.join(dispatch_targets) if dispatch_targets else 'registered contact'}."
                    ),
                    "masked_email": masked_email,
                    "masked_phone": masked_phone,
                    "aadhaar": aadhaar,
                    "voter_name": voter["name"],
                    **scores,
                    "ml_conf": round(ml_conf * 100, 1),
                    "email_sent": email_sent,
                    "sms_sent": sms_sent,
                }
            )

        _start_voter_session(voter)
        _send_confirmation(voter)

        return jsonify(
            {
                "status": "success",
                "message": (
                    f"Biometrics Verified! Welcome, {voter['name']}. "
                    "Access granted to ballot."
                ),
                **scores,
                "redirect": _vote_url(),
            }
        )
    except Exception as exc:
        import traceback
        traceback.print_exc()
        err_payload = {
            "status": "error",
            "message": f"Server authentication error: {str(exc)}",
        }
        if "scores" in locals() and isinstance(scores, dict):
            err_payload.update(scores)
        return jsonify(err_payload), 500


@authentication_bp.route("/api/verify-auth-otp", methods=["POST"])
def verify_auth_otp():
    data = request_data()
    aadhaar = (data.get("aadhaar") or "").strip()
    otp_code = (data.get("otp") or "").strip()

    if not aadhaar or not otp_code:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Aadhaar and OTP code are required.",
                }
            ),
            400,
        )

    voter = get_voter_by_aadhaar(aadhaar)
    if not voter:
        return jsonify({"status": "error", "message": "Voter record not found."}), 404

    if voter.get("has_voted"):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Duplicate voting blocked: You have already cast your vote.",
                }
            ),
            400,
        )

    verified, message = verify_otp(aadhaar, otp_code, purpose="auth")
    if not verified:
        return jsonify({"status": "error", "message": message}), 400

    _start_voter_session(voter)
    _send_confirmation(voter)
    clear_otp(aadhaar, purpose="auth")

    return jsonify(
        {
            "status": "success",
            "message": f"2FA OTP Verified! Welcome, {voter['name']}.",
            "redirect": _vote_url(),
        }
    )


@authentication_bp.route("/api/resend-auth-otp", methods=["POST"])
def resend_auth_otp():
    data = request_data()
    aadhaar = (data.get("aadhaar") or "").strip()

    if not aadhaar:
        return jsonify({"status": "error", "message": "Aadhaar number is required."}), 400

    voter = get_voter_by_aadhaar(aadhaar)
    if not voter:
        return jsonify({"status": "error", "message": "Voter record not found."}), 404

    if voter.get("has_voted"):
        return jsonify({"status": "error", "message": "You have already cast your vote."}), 400

    otp_code = create_otp(aadhaar, purpose="auth", expiry_seconds=OTP_EXPIRY_SECONDS)
    email_sent, email_message = send_authentication_otp_email(
        voter["email"],
        voter["name"],
        otp_code,
        expiry_minutes=OTP_EXPIRY_SECONDS // 60,
    )
    masked = mask_email(voter["email"])

    return jsonify(
        {
            "status": "success" if email_sent else "error",
            "message": (
                f"A fresh 2FA OTP has been sent to your registered email ({masked})."
                if email_sent
                else f"Could not send email: {email_message}"
            ),
            "masked_email": masked,
            "email_sent": email_sent,
        }
    )


def _duplicate_vote_payload(evaluation, aadhaar: str, scores):
    """Builds the response for a fingerprint/face duplicate-vote block."""
    if evaluation.has_voted_fp:
        voter_info = evaluation.voted_voter_fp or {}
        return jsonify(
            {
                "status": "error",
                "is_duplicate": True,
                "is_duplicate_vote": True,
                "message": (
                    "Duplicate Voting Blocked! This fingerprint has already been "
                    f"used to cast a vote by '{voter_info.get('name')}' "
                    f"({voter_info.get('aadhaar_number')}). You cannot vote twice!"
                ),
                "duplicate_info": evaluation.voted_voter_fp,
                **scores,
            }
        )

    face_info = evaluation.voted_voter_face
    if (
        evaluation.has_voted_face
        and face_info
        and not face_info.get("matches_claimed")
    ):
        return jsonify(
            {
                "status": "error",
                "is_duplicate": True,
                "is_duplicate_vote": True,
                "message": (
                    "Duplicate Voting Blocked! This face has already cast a vote "
                    f"under '{face_info.get('name')}' "
                    f"({face_info.get('aadhaar_number')}). You cannot vote twice!"
                ),
                "duplicate_info": face_info,
                **scores,
            }
        )

    return None


def _start_voter_session(voter) -> None:
    session["voter_id"] = voter["voter_id"]
    session["voter_name"] = voter["name"]
    session["voter_email"] = voter.get("email")


def _send_confirmation(voter) -> None:
    if not voter.get("email"):
        return
    try:
        send_authentication_confirmation_email(
            voter["email"], voter["name"], voter.get("aadhaar_number", "")
        )
    except Exception:  # pragma: no cover - email failures never block voting
        pass


def _vote_url() -> str:
    return url_for("voting.vote")


@authentication_bp.route("/api/test-email")
def test_email():
    from config import settings
    target = request.args.get("to") or settings.smtp_user or "tejaskumar7519@gmail.com"
    success, msg = send_authentication_otp_email(target, "Tejas Kumar", "123456", 5)
    return jsonify({
        "status": "success" if success else "error",
        "to": target,
        "smtp_user": settings.smtp_user,
        "message": msg
    })
