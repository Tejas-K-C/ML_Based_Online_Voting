"""Voter registration and email OTP endpoints."""

from __future__ import annotations

from flask import Blueprint, jsonify, render_template, request, url_for

from config import OTP_EXPIRY_SECONDS, OTP_REGISTRATION_ENABLED
from database.db import get_voter_by_aadhaar, get_voter_by_email, register_voter
from modules.email_module import (
    send_registration_confirmation_email,
    send_registration_otp_email,
)
from modules.face_module import (
    capture_face_encoding,
    check_duplicate_face,
    discard_verification_crop,
)
from modules.otp_manager import clear_otp, create_otp, is_verified, mask_email, verify_otp
from modules.voice_module import (
    VoiceModelUnavailable,
    check_duplicate_voice,
    enroll_voice,
)
from routes.helpers import (
    aadhaar_validation_error,
    dual_fingerprint_input,
    face_input,
    fingerprint_input,
    request_data,
    voice_bytes,
)
from services.fingerprint_service import (
    check_fingerprint_duplicate,
    check_registration_fingerprint,
)

registration_bp = Blueprint("registration", __name__)


@registration_bp.route("/api/check-fingerprint-duplicate", methods=["POST"])
def check_fingerprint_duplicate_route():
    """Checks whether a fingerprint belongs to an existing voter.

    Kept for backwards compatibility with the original API path.
    """
    data = request_data()
    image_data = data.get("image_data")
    claimed_aadhaar = data.get("claimed_aadhaar")

    if not image_data:
        return jsonify({"is_duplicate": False, "duplicate_info": None})

    is_duplicate, duplicate_info = check_fingerprint_duplicate(
        image_data, claimed_aadhaar
    )
    return jsonify(
        {"is_duplicate": is_duplicate, "duplicate_info": duplicate_info}
    )


@registration_bp.route("/api/send-registration-otp", methods=["POST"])
def send_registration_otp():
    data = request.get_json(silent=True) or request.form
    email = (data.get("email") or "").strip()
    name = (data.get("name") or "Voter").strip()
    aadhaar = (data.get("aadhaar") or "").strip()

    if not email or "@" not in email or "." not in email:
        return (
            jsonify(
                {"status": "error", "message": "Please enter a valid email address."}
            ),
            400,
        )

    if aadhaar:
        error = aadhaar_validation_error(aadhaar)
        if error:
            return jsonify({"status": "error", "message": error}), 400
        if get_voter_by_aadhaar(aadhaar):
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "This Aadhaar number is already registered.",
                    }
                ),
                400,
            )

    if get_voter_by_email(email):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "This Email address is already registered.",
                }
            ),
            400,
        )

    otp_code = create_otp(
        email, purpose="register", expiry_seconds=OTP_EXPIRY_SECONDS
    )
    email_sent, _ = send_registration_otp_email(
        email, name, otp_code, expiry_minutes=OTP_EXPIRY_SECONDS // 60
    )

    phone = (data.get("phone_number") or data.get("phone") or "").strip()
    sms_sent = False
    if phone:
        try:
            from modules.sms_module import send_mobile_otp
            sms_sent, _ = send_mobile_otp(
                phone, name, otp_code, expiry_minutes=OTP_EXPIRY_SECONDS // 60
            )
        except Exception as sms_err:
            print(f"[SMS WARNING] Registration SMS dispatch error: {sms_err}")

    masked = mask_email(email)
    msg_target = f"{masked} and Mobile" if phone else masked
    return jsonify(
        {
            "status": "success",
            "message": f"Verification code sent to {msg_target}. Please check your inbox.",
            "masked_email": masked,
            "email_sent": email_sent,
            "sms_sent": sms_sent,
        }
    )


@registration_bp.route("/api/verify-registration-otp", methods=["POST"])
def verify_registration_otp():
    data = request.get_json(silent=True) or request.form
    email = (data.get("email") or "").strip()
    otp = (data.get("otp") or "").strip()

    if not email or not otp:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Email and OTP code are required.",
                }
            ),
            400,
        )

    verified, message = verify_otp(email, otp, purpose="register")
    if verified:
        return jsonify(
            {"status": "success", "message": "Email verified successfully!"}
        )
    return jsonify({"status": "error", "message": message}), 400


@registration_bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template(
            "register.html", otp_registration_enabled=OTP_REGISTRATION_ENABLED
        )

    try:
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        aadhaar = request.form.get("aadhaar", "").strip()

        if not name or not email or not aadhaar:
            return jsonify(
                {
                    "status": "error",
                    "message": (
                        "Please enter a valid name, email address, and 12-digit "
                        "Aadhaar number."
                    ),
                }
            )

        error = aadhaar_validation_error(aadhaar)
        if error:
            return jsonify({"status": "error", "message": error})

        if "@" not in email or "." not in email:
            return jsonify(
                {"status": "error", "message": "Please enter a valid email address."}
            )

        if get_voter_by_aadhaar(aadhaar):
            return jsonify(
                {
                    "status": "error",
                    "message": "This Aadhaar number is already registered.",
                }
            )

        if get_voter_by_email(email):
            return jsonify(
                {"status": "error", "message": "This Email address is already registered."}
            )

        otp_response = _verify_or_request_registration_otp(email, name)
        if otp_response is not None:
            return otp_response

        # 1. Face Enrolment
        face_response, face_template, snapshot = _enrol_face(name)
        if face_response is not None:
            return face_response

        # 2. Voice Enrolment
        try:
            voice_response, voice_template = _enrol_voice(voice_bytes())
        except VoiceModelUnavailable as error:
            discard_verification_crop(name)
            return jsonify({"status": "error", "message": str(error)}), 503
        if voice_response is not None:
            discard_verification_crop(name)
            return voice_response

        # 3. Fingerprint Enrolment
        fp_response, fp_template = _enrol_fingerprint()
        if fp_response is not None:
            discard_verification_crop(name)
            return fp_response

        register_voter(
            name,
            aadhaar,
            email,
            face_template,
            snapshot,
            fp_template,
            voice_template,
        )
        clear_otp(email, purpose="register")

        email_sent, email_message = send_registration_confirmation_email(
            email, name, aadhaar
        )
        success_message = f"Voter '{name}' registered successfully!"
        if not email_sent and email_message:
            success_message += f" (Note: Email could not be delivered to {email}: {email_message})"

        return jsonify(
            {
                "status": "success",
                "message": success_message,
                "email_sent": email_sent,
                "redirect": url_for(
                    "authentication.authenticate", aadhaar=aadhaar, registered=1
                ),
            }
        )
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({
            "status": "error",
            "message": f"Server registration error: {str(exc)}"
        }), 500


def _verify_or_request_registration_otp(email: str, name: str):
    if not OTP_REGISTRATION_ENABLED or is_verified(email, purpose="register"):
        return None

    otp = request.form.get("email_otp", "").strip()
    if otp:
        verified, error = verify_otp(email, otp, purpose="register")
        if verified:
            return None
        return jsonify(
            {"status": "error", "message": f"Email Verification Failed: {error}"}
        )

    otp_code = create_otp(email, purpose="register", expiry_seconds=OTP_EXPIRY_SECONDS)
    send_registration_otp_email(
        email, name, otp_code, expiry_minutes=OTP_EXPIRY_SECONDS // 60
    )
    masked = mask_email(email)
    return jsonify(
        {
            "status": "otp_required",
            "message": (
                f"Verification code sent to {masked}. Please enter the 6-digit "
                "OTP to complete registration."
            ),
            "masked_email": masked,
        }
    )


def _enrol_voice(audio_bytes):
    diagnostics = {}
    template = enroll_voice(audio_bytes, diagnostics)
    if template is None:
        details = diagnostics.get(
            "reason",
            "The recording was missing, too short, or too quiet. Try recording again.",
        )
        audio_summary = ""
        if diagnostics.get("sample_rate") and diagnostics.get("duration_seconds") is not None:
            audio_summary = (
                f" (received {diagnostics['duration_seconds']:.2f}s at "
                f"{diagnostics['sample_rate']} Hz, RMS {diagnostics.get('rms', 0):.6f}, "
                f"peak {diagnostics.get('peak', 0):.6f})"
            )
        return (
            jsonify(
                {
                    "status": "error",
                    "message": (
                        f"Voice enrolment failed: {details}{audio_summary} "
                        "Click 'Record Voice Sample' and speak clearly for the "
                        "full recording."
                    ),
                }
            ),
            None,
        )

    is_duplicate, match = check_duplicate_voice(audio_bytes)
    if is_duplicate:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": (
                        "Biometric duplicate detected! This voice is already "
                        f"recognised under '{match['name']}' "
                        f"(Aadhaar: {match['aadhaar_number']})."
                    ),
                }
            ),
            None,
        )
    return None, template


def _enrol_fingerprint():
    thumb, index = dual_fingerprint_input()
    if thumb or index:
        check = check_registration_fingerprint(
            thumb_input=thumb,
            index_input=index,
            nm_points=request.form.get("fingerprint_nm_points"),
            q_score=request.form.get("fingerprint_q_score"),
        )
    else:
        check = check_registration_fingerprint(
            fingerprint_input(),
            nm_points=request.form.get("fingerprint_nm_points"),
            q_score=request.form.get("fingerprint_q_score"),
        )
    if check.blocked or check.template is None:
        return (
            jsonify({"status": "error", "message": check.message}),
            None,
        )
    return None, check.template


def _enrol_face(name: str):
    captured_face = face_input()
    face_template, snapshot = capture_face_encoding(
        voter_name=name.replace(" ", "_"),
        image_input=captured_face,
        allow_webcam=False,
    )
    if face_template is None or snapshot is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": (
                        "Face capture failed. Please align your face inside the "
                        "framing box and capture."
                    ),
                }
            ),
            None,
            None,
        )

    is_duplicate, match = check_duplicate_face(
        face_template, image_input=captured_face
    )
    if is_duplicate:
        discard_verification_crop(name)
        return (
            jsonify(
                {
                    "status": "error",
                    "message": (
                        "Biometric duplicate detected! This face is already "
                        f"registered under '{match['name']}' "
                        f"(Aadhaar: {match['aadhaar_number']})."
                    ),
                }
            ),
            None,
            None,
        )
    return None, face_template, snapshot
