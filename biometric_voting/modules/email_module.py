"""Email notifications for registration, authentication, voting, and OTPs.

When SMTP credentials are not configured the module falls back to printing the
message to the console, which keeps local development fully functional.
"""

from __future__ import annotations

import html
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Iterable, Optional, Tuple

from config import settings

_HEADER_GRADIENTS = {
    "blue": "linear-gradient(135deg, #1e3c72 0%, #2a5298 100%)",
    "sky": "linear-gradient(135deg, #0ea5e9 0%, #2563eb 100%)",
    "green": "linear-gradient(135deg, #059669 0%, #10b981 100%)",
    "otp": "linear-gradient(135deg, #0284c7 0%, #2563eb 100%)",
    "otp2fa": "linear-gradient(135deg, #059669 0%, #0284c7 100%)",
}

_EMAIL_CSS = """
body { font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
       background-color: #f4f7f9; margin: 0; padding: 20px; color: #333; }
.card { max-width: 580px; margin: 0 auto; background: #ffffff; border-radius: 12px;
        overflow: hidden; box-shadow: 0 4px 15px rgba(0,0,0,0.08); }
.header { color: white; padding: 28px 24px; text-align: center; }
.header h1 { margin: 0; font-size: 22px; font-weight: 600; letter-spacing: 0.5px; }
.content { padding: 28px 24px; }
.badge { display: inline-block; font-weight: 600; padding: 6px 14px;
         border-radius: 20px; font-size: 13px; margin-bottom: 18px; }
.table { width: 100%; border-collapse: collapse; margin: 16px 0;
         background: #f9fbfd; border-radius: 8px; overflow: hidden; }
.table td { padding: 12px 16px; border-bottom: 1px solid #eef2f6; font-size: 14px; }
.table td.lbl { color: #64748b; font-weight: 500; width: 40%; }
.table td.val { color: #1e293b; font-weight: 600; }
.footer { padding: 18px 24px; background: #f8fafc; text-align: center;
          font-size: 12px; color: #94a3b8; border-top: 1px solid #e2e8f0; }
.otp-container { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
                 border: 2px dashed #38bdf8; border-radius: 14px; padding: 24px;
                 margin: 24px auto; max-width: 380px;
                 box-shadow: inset 0 2px 8px rgba(0,0,0,0.3); }
.otp-code { font-family: 'Courier New', Courier, monospace; font-size: 38px;
            font-weight: 800; color: #38bdf8; letter-spacing: 8px; margin: 0;
            text-shadow: 0 0 12px rgba(56,189,248,0.4); }
.otp-hint { color: #94a3b8; font-size: 12px; margin-top: 8px; }
.info-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
            padding: 14px 18px; margin: 20px 0; text-align: left;
            font-size: 13px; line-height: 1.5; color: #475569; }
"""


def _format_time(moment: Optional[datetime] = None) -> str:
    return (moment or datetime.now()).strftime("%A, %d %B %Y at %I:%M:%S %p")


def _escape(value) -> str:
    return html.escape(str(value or ""), quote=True)


def _layout(
    *,
    title: str,
    subtitle: str,
    header_color: str,
    badge_text: str,
    badge_background: str,
    badge_color: str,
    content: str,
    footer: str,
) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8"/>
  <style>{_EMAIL_CSS}</style>
</head>
<body>
  <div class="card">
    <div class="header" style="background: {_HEADER_GRADIENTS[header_color]};">
      <h1>{title}</h1>
      <p style="margin: 6px 0 0 0; opacity: 0.9; font-size: 14px;">{subtitle}</p>
    </div>
    <div class="content">
      <div class="badge" style="background: {badge_background}; color: {badge_color};">
        {badge_text}
      </div>
      {content}
    </div>
    <div class="footer">{footer}</div>
  </div>
</body>
</html>"""


def _info_table(rows: Iterable[Tuple[str, str]]) -> str:
    body = "".join(
        f'<tr><td class="lbl">{_escape(label)}</td>'
        f'<td class="val">{_escape(value)}</td></tr>'
        for label, value in rows
    )
    return f'<table class="table">{body}</table>'


def _paragraph(text: str) -> str:
    return f'<p style="font-size: 14px; color: #475569; line-height: 1.5;">{text}</p>'


def _otp_content(display_code: str, expiry_minutes: int, info_html: str) -> str:
    return f"""
      <div class="otp-container">
        <div class="otp-code">{_escape(display_code)}</div>
        <div class="otp-hint">Valid for {expiry_minutes} minutes</div>
      </div>
      <div class="info-box">{info_html}</div>
    """


def _send_email_helper(
    to_email: str, subject: str, plain_body: str, html_body: Optional[str] = None
) -> Tuple[bool, str]:
    """Dispatches an email via SMTP, or prints a mock message when unconfigured."""
    password = (settings.smtp_password or "").replace(" ", "").strip()
    sender = settings.smtp_sender
    user = settings.smtp_user.strip()

    if not user or not password:
        _print_mock_email(to_email, sender, subject, plain_body)
        return True, "Mock email displayed in console."

    message = MIMEMultipart("alternative")
    message["From"] = sender
    message["To"] = to_email
    message["Subject"] = subject
    message.attach(MIMEText(plain_body, "plain"))
    if html_body:
        message.attach(MIMEText(html_body, "html"))

    server = None
    try:
        try:
            server = smtplib.SMTP(
                settings.smtp_server, settings.smtp_port, timeout=settings.smtp_timeout
            )
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(user, password)
        except (smtplib.SMTPAuthenticationError, smtplib.SMTPServerDisconnected):
            _close_quietly(server)
            server = smtplib.SMTP_SSL(
                settings.smtp_server, 465, timeout=settings.smtp_timeout
            )
            server.login(user, password)

        server.sendmail(user, to_email, message.as_string())
        server.quit()
        print(f"[EMAIL SUCCESS] Email '{subject}' sent to {to_email}")
        return True, "Email sent successfully."

    except Exception as error:
        _close_quietly(server)
        detail = _friendly_error(error)
        if "BadCredentials" in detail:
            print(
                f"[EMAIL NOTICE] Gmail rejected the app password for '{user}'. "
                "Generate a new 16-character app password at "
                "https://myaccount.google.com/apppasswords and update SMTP_PASSWORD."
            )
        print(f"[EMAIL ERROR] Failed to send email to {to_email}: {detail}")
        print("[EMAIL FALLBACK] Server fallback: Displaying email and OTP code in console:")
        _print_mock_email(to_email, sender, subject, plain_body)
        return False, detail


def _close_quietly(server) -> None:
    if server is None:
        return
    try:
        server.close()
    except Exception:
        pass


def _friendly_error(error: Exception) -> str:
    message = str(error)
    if "Connection unexpectedly closed" in message or "BadCredentials" in message:
        return (
            "Gmail rejected the app password (535 BadCredentials). Generate a fresh "
            "16-character app password at https://myaccount.google.com/apppasswords."
        )
    return message


def _print_mock_email(
    to_email: str, sender: str, subject: str, plain_body: str
) -> None:
    print("\n" + "=" * 75)
    print("[EMAIL MOCK] SMTP credentials are not configured.")
    print(f"[EMAIL MOCK] To      : {to_email}")
    print(f"[EMAIL MOCK] From    : {sender}")
    print(f"[EMAIL MOCK] Subject : {subject}")
    print("-" * 75)
    for line in plain_body.splitlines():
        print(f"  {line}")
    print("=" * 75 + "\n")


# ─────────────────────────────────────────────────────────────
# Public email builders
# ─────────────────────────────────────────────────────────────


def send_registration_confirmation_email(
    voter_email: str, voter_name: str, aadhaar: str = ""
) -> Tuple[bool, str]:
    masked_aadhaar = _masked_aadhaar(aadhaar, "Registered")
    now = _format_time()
    subject = "SecureVote Registration Successful"

    plain_body = f"""Dear {voter_name},

Congratulations! You have successfully registered to vote with SecureVote
(Biometric Online Voting System).

==================================================
REGISTRATION DETAILS
==================================================
Voter Name      : {voter_name}
Registered Email: {voter_email}
Aadhaar Number  : {masked_aadhaar}
Date & Time     : {now}
Status          : VERIFIED & REGISTERED
==================================================

You are now eligible to cast your vote. Visit the authentication portal with
your 12-digit Aadhaar number and pass biometric verification.

Thank you for being a part of secure digital democracy!

Best regards,
SecureVote Election Commission
"""

    content = f"""
      {_paragraph(f'Dear <strong>{_escape(voter_name)}</strong>,')}
      {_paragraph("Your voter profile has been successfully registered and encrypted into the secure biometric database.")}
      {_info_table([
          ("Voter Name", voter_name),
          ("Registered Email", voter_email),
          ("Aadhaar (Masked)", masked_aadhaar),
          ("Registration Time", now),
          ("Status", "Verified & Registered"),
      ])}
      <p style="font-size: 13px; color: #64748b; margin-top: 20px;">
        When voting opens, authenticate with your Aadhaar number and biometrics
        to cast your secure ballot.
      </p>
    """
    html_body = _layout(
        title="🗳️ SecureVote System",
        subtitle="Voter Registration Confirmation",
        header_color="blue",
        badge_text="✓ Registration Successful",
        badge_background="#e8f5e9",
        badge_color="#2e7d32",
        content=content,
        footer="SecureVote Election Commission • Automated Security Notification",
    )
    return _send_email_helper(voter_email, subject, plain_body, html_body)


def send_authentication_confirmation_email(
    voter_email: str, voter_name: str, aadhaar: str = ""
) -> Tuple[bool, str]:
    masked_aadhaar = _masked_aadhaar(aadhaar, "Verified")
    now = _format_time()
    subject = "SecureVote - Biometric Authentication Alert"

    plain_body = f"""Dear {voter_name},

This is an official security alert confirming that your biometric
authentication was SUCCESSFUL on SecureVote.

==================================================
AUTHENTICATION DETAILS
==================================================
Voter Name      : {voter_name}
Aadhaar Number  : {masked_aadhaar}
Date & Time     : {now}
Authentication  : Facial Recognition + Fingerprint Verified
Status          : AUTHORIZED TO VOTE
==================================================

You have been granted access to the voting ballot. If this was not you, please
report this immediately to the polling officer.

Best regards,
SecureVote Election Commission
"""

    content = f"""
      {_paragraph(f'Dear <strong>{_escape(voter_name)}</strong>,')}
      {_paragraph("Your biometric verification has passed all security checks, and your voting session is active.")}
      {_info_table([
          ("Voter Name", voter_name),
          ("Aadhaar (Masked)", masked_aadhaar),
          ("Verified At", now),
          ("Security Status", "Face + Biometric Verified"),
      ])}
    """
    html_body = _layout(
        title="🔐 SecureVote Security Alert",
        subtitle="Biometric Authentication Confirmed",
        header_color="sky",
        badge_text="🔒 Biometrics Verified",
        badge_background="#e0f2fe",
        badge_color="#0369a1",
        content=content,
        footer="SecureVote Election Commission • Security Alert",
    )
    return _send_email_helper(voter_email, subject, plain_body, html_body)


def send_voting_confirmation_email(
    voter_email: str, voter_name: str, candidate: str, timestamp=None
) -> Tuple[bool, str]:
    now = _format_time(timestamp)
    subject = "Vote Cast Successfully - Official Receipt - SecureVote"

    plain_body = f"""Dear {voter_name},

This email is your official confirmation and receipt that your vote has been
successfully cast and recorded in the Secure Online Voting System.

==================================================
BALLOT TRANSACTION RECEIPT
==================================================
Voter Name      : {voter_name}
Registered Email: {voter_email}
Voted For       : {candidate}
Timestamp       : {now}
Ballot Status   : CONFIRMED & ENCRYPTED
==================================================

Important Security Information:
- Your vote has been officially tallied.
- Your voter ID has been locked to permanently prevent duplicate voting.

Thank you for participating in the election process!

Best regards,
SecureVote Election Commission
"""

    content = f"""
      {_paragraph(f'Dear <strong>{_escape(voter_name)}</strong>,')}
      {_paragraph("Your vote has been securely recorded and sealed into the election ledger.")}
      <div style="background: #f0fdf4; border: 2px dashed #86efac; border-radius: 8px;
                  padding: 14px; text-align: center; margin: 16px 0;">
        <div style="font-size: 12px; text-transform: uppercase; color: #166534;
                    font-weight: 700; letter-spacing: 1px;">Your Vote Selection</div>
        <div style="font-size: 18px; color: #14532d; font-weight: 700; margin-top: 4px;">
          {_escape(candidate)}
        </div>
      </div>
      {_info_table([
          ("Voter Name", voter_name),
          ("Registered Email", voter_email),
          ("Time of Vote", now),
          ("Ballot Status", "Confirmed & Counted"),
      ])}
      <p style="font-size: 13px; color: #64748b; margin-top: 20px;">
        Double voting protection is now active. Your registered voter ID is
        permanently marked as voted for this election cycle.
      </p>
    """
    html_body = _layout(
        title="🗳️ Official Voting Receipt",
        subtitle="SecureVote Online System",
        header_color="green",
        badge_text="✓ Ballot Recorded & Sealed",
        badge_background="#ecfdf5",
        badge_color="#047857",
        content=content,
        footer="SecureVote Election Commission • Official Digital Record",
    )
    return _send_email_helper(voter_email, subject, plain_body, html_body)


def send_registration_otp_email(
    voter_email: str, voter_name: str, otp_code: str, expiry_minutes: int = 10
) -> Tuple[bool, str]:
    display_code = _display_otp(otp_code)
    subject = f"SecureVote - Registration Verification OTP: {otp_code}"

    plain_body = f"""Dear {voter_name},

Thank you for registering on SecureVote (Biometric Online Voting System).

Your One-Time Password (OTP) for voter registration is:

==================================================
        {display_code}
==================================================

This OTP is valid for {expiry_minutes} minutes.
Enter this 6-digit code on the registration page to verify your email address.

Security Advisory:
- Never share your OTP with anyone, including election officers.
- If you did not initiate this registration request, please disregard this email.

Generated at: {_format_time()}

Best regards,
SecureVote Election Commission
"""

    content = f"""
      {_paragraph(f'Dear <strong>{_escape(voter_name)}</strong>,')}
      {_paragraph("Use the One-Time Password below to verify your email address and complete your biometric voting registration:")}
      {_otp_content(display_code, expiry_minutes, """
        🛡️ <strong>Security Notice:</strong><br/>
        • This OTP is strictly confidential. Never share this code with anyone.<br/>
        • SecureVote will never call or message you asking for this OTP.<br/>
        • If you did not register on SecureVote, you can safely ignore this email.
      """)}
    """
    html_body = _layout(
        title="🗳️ SecureVote Portal",
        subtitle="Voter Identity Verification Service",
        header_color="otp",
        badge_text="🔐 Voter Registration OTP",
        badge_background="#e0f2fe",
        badge_color="#0369a1",
        content=content,
        footer=(
            "SecureVote Biometric Online Voting System • Automated Verification Service<br/>"
            "Official Digital Election Security Protocol"
        ),
    )
    return _send_email_helper(voter_email, subject, plain_body, html_body)


def send_authentication_otp_email(
    voter_email: str, voter_name: str, otp_code: str, expiry_minutes: int = 5
) -> Tuple[bool, str]:
    display_code = _display_otp(otp_code)
    subject = f"SecureVote - Biometric 2FA Verification OTP: {otp_code}"

    plain_body = f"""Dear {voter_name},

Your biometric authentication (Face + Fingerprint) was SUCCESSFUL on SecureVote.

To complete Two-Factor Authentication (2FA) and access your voting ballot,
enter this OTP:

==================================================
        {display_code}
==================================================

This OTP is valid for {expiry_minutes} minutes.

Security Warning:
- If you did NOT attempt to vote right now, someone may be attempting an
  unauthorized login.
- Contact the election monitoring booth immediately if this was not you.

Generated at: {_format_time()}

Best regards,
SecureVote Election Commission
"""

    content = f"""
      {_paragraph(f'Dear <strong>{_escape(voter_name)}</strong>,')}
      {_paragraph("Your biometrics have passed verification. Enter the 2FA code below to unlock the voting ballot:")}
      {_otp_content(display_code, expiry_minutes, """
        🔒 <strong>Two-Factor Authentication Active:</strong><br/>
        • Multimodal Biometrics (Face + Fingerprint) confirmed: <strong>MATCHED</strong><br/>
        • This OTP provides final secondary verification to protect against unauthorized ballot access.<br/>
        • If you did not initiate this authentication, report it immediately to election supervisors.
      """)}
    """
    html_body = _layout(
        title="🔐 Biometric 2FA Security",
        subtitle="Two-Factor Voter Authentication",
        header_color="otp2fa",
        badge_text="✓ Biometrics Verified • OTP Required",
        badge_background="#ecfdf5",
        badge_color="#047857",
        content=content,
        footer=(
            "SecureVote Biometric Online Voting System • Official 2FA Gateway<br/>"
            "Double-Blind Cryptographic Voting Safeguard"
        ),
    )
    return _send_email_helper(voter_email, subject, plain_body, html_body)


def _masked_aadhaar(aadhaar: str, fallback: str) -> str:
    return f"XXXX-XXXX-{aadhaar[-4:]}" if len(aadhaar or "") >= 4 else (aadhaar or fallback)


def _display_otp(otp_code: str) -> str:
    return f"{otp_code[:3]} {otp_code[3:]}" if len(otp_code) == 6 else otp_code
