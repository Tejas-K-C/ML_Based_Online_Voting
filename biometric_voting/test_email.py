# test_email.py - Simple diagnostic tool to verify Gmail SMTP configuration
import smtplib
import config

print("=" * 60)
print("SECUREVOTE EMAIL DIAGNOSTIC TEST")
print("=" * 60)
print(f"SMTP Server   : {config.SMTP_SERVER}:{config.SMTP_PORT}")
print(f"SMTP Sender   : {config.SMTP_USER}")
cleaned_pwd = (config.SMTP_PASSWORD or "").replace(" ", "").strip()
print(f"App Password  : {'*' * (len(cleaned_pwd) - 4) + cleaned_pwd[-4:] if len(cleaned_pwd) >= 4 else '(empty)'} (length: {len(cleaned_pwd)})")
print("-" * 60)

if not config.SMTP_USER or not cleaned_pwd:
    print("[ERROR] SMTP_USER or SMTP_PASSWORD is not configured in config.py")
    exit(1)

test_recipient = input(f"Enter recipient email to send test to [{config.SMTP_USER}]: ").strip()
if not test_recipient:
    test_recipient = config.SMTP_USER

print(f"\nAttempting to connect and authenticate with smtp.gmail.com...")

server = None
success = False
try:
    # Try Port 587 STARTTLS
    print("1. Trying Port 587 (STARTTLS)...")
    server = smtplib.SMTP(config.SMTP_SERVER, config.SMTP_PORT, timeout=12)
    server.ehlo()
    server.starttls()
    server.ehlo()
    server.login(config.SMTP_USER, cleaned_pwd)
    print("   [OK] Authenticated successfully on Port 587!")
    success = True
except Exception as e587:
    print(f"   [!] Port 587 failed: {e587}")
    # Try Port 465 SSL
    try:
        print("2. Trying Port 465 (SSL fallback)...")
        if server:
            try: server.close()
            except: pass
        server = smtplib.SMTP_SSL(config.SMTP_SERVER, 465, timeout=12)
        server.login(config.SMTP_USER, cleaned_pwd)
        print("   [OK] Authenticated successfully on Port 465!")
        success = True
    except Exception as e465:
        print(f"   [!] Port 465 also failed: {e465}")

if not success:
    print("\n" + "=" * 60)
    print("GOOGLE REJECTED THE APP PASSWORD (535 BadCredentials)")
    print("=" * 60)
    print(f"Why this happens:")
    print(f"Google rejected the password for '{config.SMTP_USER}'.")
    print(f"The App Password MUST be generated from the exact Google Account: {config.SMTP_USER}")
    print(f"If you were logged into a different Google account in your browser when generating it,")
    print(f"Google will return 535 BadCredentials.")
    print("\nTo fix this in 1 minute:")
    print("1. Open your browser and go to:")
    print("   https://myaccount.google.com/apppasswords")
    print("2. Sign in with your Google Account.")
    print("3. Enter 'SecureVote' as App Name and click 'Create'.")
    print("4. Copy the new 16-character code (e.g. 'abcd efgh ijkl mnop').")
    print("5. Open config.py and update:")
    print("   SMTP_PASSWORD = 'your-new-16-character-password'")
    print("6. Run: python test_email.py")
    print("=" * 60)
    exit(1)

# Send test message
try:
    from email.mime.text import MIMEText
    msg = MIMEText("This is a test notification from SecureVote Biometric System. Your SMTP configuration is working perfectly!", "plain")
    msg["Subject"] = "SecureVote - SMTP Diagnostic Test Successful"
    msg["From"] = config.SMTP_SENDER
    msg["To"] = test_recipient
    server.sendmail(config.SMTP_USER, test_recipient, msg.as_string())
    server.quit()
    print(f"\n[SUCCESS] Test email has been delivered to: {test_recipient}")
    print("Check your phone/inbox now!")
except Exception as e:
    print(f"[ERROR] Failed to dispatch message: {e}")
