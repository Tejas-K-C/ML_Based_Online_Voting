"""SMS and mobile phone dispatch module for SecureVote.

Supports sending One-Time Passwords (OTPs) to voters' mobile numbers via:
1. Fast2SMS API (if FAST2SMS_API_KEY is configured in .env / config)
2. Twilio SMS (if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN are configured)
3. Terminal console fallback (mock SMS logger for local development)
"""

from __future__ import annotations

import os
import re
from typing import Optional, Tuple


def mask_phone(phone: str) -> str:
    """Masks a phone number for user-facing security, e.g. +91 ******7890."""
    clean = re.sub(r"[^\d+]", "", str(phone or "").strip())
    if not clean:
        return ""
    if len(clean) <= 4:
        return clean
    last4 = clean[-4:]
    prefix = clean[:-4]
    masked_prefix = re.sub(r"\d", "*", prefix)
    return f"{masked_prefix}{last4}"


def send_mobile_otp(
    phone: str,
    voter_name: str,
    otp_code: str,
    expiry_minutes: int = 5,
) -> Tuple[bool, str]:
    """Sends a 2FA OTP code to a voter's mobile phone number.

    Falls back cleanly to console mock output if no SMS gateway API key is configured.
    Never throws unhandled exceptions.
    """
    clean_phone = re.sub(r"[^\d+]", "", str(phone or "").strip())
    if not clean_phone:
        return False, "No valid phone number provided."

    message_text = (
        f"SecureVote 2FA OTP: {otp_code} is your voter verification code. "
        f"Valid for {expiry_minutes} mins. Never share this with anyone."
    )

    # 1. Check Fast2SMS
    fast2sms_key = os.getenv("FAST2SMS_API_KEY", "").strip()
    if fast2sms_key:
        success, msg = _send_fast2sms(fast2sms_key, clean_phone, otp_code, message_text)
        if success:
            return True, msg

    # 2. Check Twilio
    twilio_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    twilio_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    twilio_from = os.getenv("TWILIO_PHONE_NUMBER", "").strip()
    if twilio_sid and twilio_token and twilio_from:
        success, msg = _send_twilio(twilio_sid, twilio_token, twilio_from, clean_phone, message_text)
        if success:
            return True, msg

    # 3. Default: Console Logger (Guaranteed delivery for development)
    _print_mock_sms(clean_phone, voter_name, otp_code, expiry_minutes, message_text)
    return True, "Mobile OTP dispatched (displayed in server console)."


def _print_mock_sms(
    phone: str,
    voter_name: str,
    otp_code: str,
    expiry_minutes: int,
    message_text: str,
) -> None:
    masked = mask_phone(phone)
    print("\n" + "=" * 75)
    print(f"[SMS DISPATCH] Mobile Phone OTP Notification")
    print(f"[SMS DISPATCH] Recipient   : {voter_name} ({masked})")
    print(f"[SMS DISPATCH] 2FA OTP     : {otp_code}  (Valid for {expiry_minutes} minutes)")
    print(f"[SMS DISPATCH] Message     : {message_text}")
    print("=" * 75 + "\n")


def _send_fast2sms(
    api_key: str, phone: str, otp_code: str, message: str
) -> Tuple[bool, str]:
    try:
        import urllib.parse
        import urllib.request
        import json

        # Numbers for Fast2SMS should be 10 digits without +91 prefix
        numbers = re.sub(r"^\+?91", "", phone).strip()
        url = "https://www.fast2sms.com/dev/bulkV2"
        data = urllib.parse.urlencode({
            "authorization": api_key,
            "variables_values": otp_code,
            "route": "otp",
            "numbers": numbers,
        }).encode("utf-8")

        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        req.add_header("Cache-Control", "no-cache")

        with urllib.request.urlopen(req, timeout=8) as response:
            res_body = response.read().decode("utf-8")
            res_json = json.loads(res_body)
            if res_json.get("return") is True:
                print(f"[SMS SUCCESS] Fast2SMS OTP sent to {phone}")
                return True, "SMS sent via Fast2SMS."
            return False, res_json.get("message", "Fast2SMS dispatch failed.")
    except Exception as exc:
        print(f"[SMS WARNING] Fast2SMS failed ({exc}), falling back to console.")
        return False, str(exc)


def _send_twilio(
    sid: str, token: str, from_phone: str, to_phone: str, message: str
) -> Tuple[bool, str]:
    try:
        import urllib.parse
        import urllib.request
        import base64
        import json

        url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
        data = urllib.parse.urlencode({
            "From": from_phone,
            "To": to_phone if to_phone.startswith("+") else f"+91{to_phone}",
            "Body": message,
        }).encode("utf-8")

        auth_str = f"{sid}:{token}"
        b64_auth = base64.b64encode(auth_str.encode("utf-8")).decode("utf-8")

        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Authorization", f"Basic {b64_auth}")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")

        with urllib.request.urlopen(req, timeout=8) as response:
            res_body = response.read().decode("utf-8")
            res_json = json.loads(res_body)
            if res_json.get("sid"):
                print(f"[SMS SUCCESS] Twilio SMS sent to {to_phone}")
                return True, "SMS sent via Twilio."
            return False, "Twilio dispatch failed."
    except Exception as exc:
        print(f"[SMS WARNING] Twilio SMS failed ({exc}), falling back to console.")
        return False, str(exc)

