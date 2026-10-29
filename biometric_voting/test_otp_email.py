# test_otp_email.py - Diagnostic test to send OTP verification emails
import sys
import config
from modules.otp_manager import create_otp, verify_otp, mask_email
from modules.email_module import send_registration_otp_email, send_authentication_otp_email

print("=" * 65)
print("SECUREVOTE - EMAIL OTP VERIFICATION TEST")
print("=" * 65)
print(f"SMTP Server   : {config.SMTP_SERVER}:{config.SMTP_PORT}")
print(f"Sender Email  : {config.SMTP_USER}")
print(f"OTP Expiry    : {config.OTP_EXPIRY_SECONDS} seconds")
print("-" * 65)

recipient = config.SMTP_USER
if len(sys.argv) > 1:
    recipient = sys.argv[1].strip()

print(f"Recipient Email: {recipient} (Masked: {mask_email(recipient)})")
print("-" * 65)

# 1. Test Registration OTP
print("\n[STEP 1] Generating and sending Voter Registration OTP...")
reg_otp = create_otp(recipient, purpose='register', expiry_seconds=300)
ok_reg, msg_reg = send_registration_otp_email(recipient, "Tejas Kumar (Test Voter)", reg_otp, expiry_minutes=5)

if ok_reg:
    print(f"[OK] Registration OTP ({reg_otp}) sent successfully to {recipient}!")
else:
    print(f"[FAIL] Failed to send registration OTP: {msg_reg}")

# 2. Test 2FA Authentication OTP
print("\n[STEP 2] Generating and sending Biometric 2FA Authentication OTP...")
auth_otp = create_otp("123456789012", purpose='auth', expiry_seconds=300)
ok_auth, msg_auth = send_authentication_otp_email(recipient, "Tejas Kumar (Verified Voter)", auth_otp, expiry_minutes=5)

if ok_auth:
    print(f"[OK] 2FA Authentication OTP ({auth_otp}) sent successfully to {recipient}!")
else:
    print(f"[FAIL] Failed to send authentication OTP: {msg_auth}")

# 3. Test In-Memory Verification
print("\n[STEP 3] Testing OTP Verification Logic...")
v_ok, v_msg = verify_otp(recipient, reg_otp, purpose='register')
print(f"Verifying Registration OTP '{reg_otp}': {v_msg} (Result: {v_ok})")

v_bad_ok, v_bad_msg = verify_otp(recipient, "000000", purpose='register')
print(f"Verifying Wrong OTP '000000': {v_bad_msg} (Result: {v_bad_ok})")

print("\n" + "=" * 65)
print("TEST COMPLETED! Check your email inbox for the styled OTP messages.")
print("=" * 65)
