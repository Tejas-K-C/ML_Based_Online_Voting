# ML-Based Multimodal Biometric Authentication System for Online Voting

**Team:** Tarun M (1CD23CS178), Tejas Kumar C (1CD23CS180), T Kiran Sai Reddy (1CD22CS176)  
**Guide:** Ms. Ruby Chauhan Rana | Cambridge Institute of Technology, Bengaluru

Tri-modal voter authentication (face, fingerprint, and voice) with duplicate
enrolment detection, duplicate-vote prevention, ML-based decision fusion, and
email OTP two-factor authentication.

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv biometric_env
# Windows:
biometric_env\Scripts\activate
# macOS/Linux:
source biometric_env/bin/activate

pip install -r requirements.txt
```

### 2. Configure the application

Copy the example environment file and fill in your own values:

```bash
cp .env.example .env
```

`.env` is git-ignored. The most important settings are:

| Variable | Purpose | Default |
| --- | --- | --- |
| `SECRET_KEY` | Flask session signing key | development-only value |
| `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME` | MySQL connection | `localhost:3306`, `root`, empty, `biometric_voting` |
| `SMTP_USER`, `SMTP_PASSWORD` | Email OTP / confirmation delivery | blank = console mock mode |
| `OTP_REGISTRATION_ENABLED`, `OTP_AUTHENTICATION_ENABLED` | Toggle email OTP gates | `1` (enabled) |
| `FACE_THRESHOLD`, `FINGERPRINT_THRESHOLD`, `VOICE_THRESHOLD`, `FUSION_THRESHOLD` | Authentication gates | `60`, `50`, `50`, `60` |
| `FACE_DUPLICATE_THRESHOLD` | 1:N face duplicate gate (separate from 1:1 auth) | `65` |
| `FACE_ALLOW_HAAR_FALLBACK` | Allow the development-only Haar/pixel fallback | `0` (ArcFace required) |
| `FACE_MIN_FACE_SIZE`, `FACE_MIN_SHARPNESS`, `FACE_MIN_BRIGHTNESS`, `FACE_MAX_BRIGHTNESS` | Face enrolment quality gate | `80`, `40`, `35`, `225` |
| `FACE_FRAME_CONSISTENCY`, `FACE_LIVENESS_MIN_VARIANCE`, `FACE_WEBCAM_MIN_CONSISTENCY` | Multi-frame identity, movement, and consistency gates | `0.30`, `1.5`, `60` |
| `FINGERPRINT_HARDWARE` | Use a physical ZFM/R305 sensor | `0` (software mode) |
| `ENABLE_TUNNEL` | Start the Cloudflare tunnel on launch | `1` |

Create the database once:

```sql
CREATE DATABASE biometric_voting;
```

Tables are created and upgraded automatically on the first request.

### 3. (Optional) Retrain the ML model

```bash
python -c "from modules.ml_model import train_model; train_model(force_retrain=True)"
```

### 4. Run the app

```bash
python app.py
```

Open <http://127.0.0.1:5000>.

Without either SMTP credential the application logs outgoing OTPs and
confirmation emails to the console instead of sending them, which is convenient
for local demos.

---

## Testing

```bash
python -m unittest discover -s tests -v
```

The suite covers voice, fingerprint, and face matching, Mantra PID parsing,
duplicate-vote detection, OTP lifecycle handling, score fusion, and the Flask
application factory. Tests never require MySQL or biometric hardware.

### Face verification safeguards

- Templates and probes are tagged with their feature engine (`arcface` or the
  legacy `haar` fallback). A probe is only compared with a template from the
  same engine, so model changes cannot silently produce a meaningless score.
- Enrolment requires exactly one face and applies size, sharpness, brightness,
  and multi-frame identity checks. Additional samples are real frames; the
  module no longer manufactures synthetic embeddings.
- The snapshot gate only runs when a genuinely separate verification frame was
  captured. Single-frame browser enrolments skip it instead of comparing a face
  with itself.
- Liveness fails closed and is only a movement heuristic, not a substitute for
  a dedicated anti-spoofing SDK.
- Legacy voters enrolled with the old Haar template continue to authenticate
  and are still covered by duplicate detection. Re-enrol them when convenient
  to upgrade to ArcFace.

---

## Project Structure

```
biometric_voting/
├── app.py                    App factory + development entry point
├── config.py                 Env-driven settings and compatibility aliases
├── routes/
│   ├── main.py               Landing page and results dashboard
│   ├── registration.py       Voter registration and email OTP
│   ├── authentication.py     Biometric verification and 2FA OTP
│   ├── scoring.py            Live per-capture biometric score API
│   ├── voting.py             Ballot display and vote casting
│   ├── mobile.py             Mobile-to-laptop fingerprint sync
│   ├── mantra.py             Mantra scanner status and capture APIs
│   └── helpers.py            Shared request parsing helpers
├── services/
│   ├── biometric_service.py  Tri-modal authentication orchestration
│   ├── scoring_service.py    Immediate per-modality match percentages
│   └── fingerprint_service.py Fingerprint enrolment/duplicate workflows
├── modules/
│   ├── face_module.py        Face capture, matching, duplicate checks
│   ├── fingerprint_module.py Sensor/software fingerprint matching
│   ├── voice_module.py       Speaker enrolment and verification
│   ├── mantra_module.py      Mantra MFS110 / RD Service integration
│   ├── ml_model.py           Random Forest decision model
│   ├── fusion.py             Score-level fusion and decision gates
│   ├── otp_manager.py        Thread-safe OTP lifecycle
│   ├── email_module.py       HTML email templates and SMTP delivery
│   ├── common.py             Image, vector, and masking utilities
│   ├── mobile_sessions.py    TTL-bounded mobile fingerprint sessions
│   └── network.py            LAN discovery and Cloudflare tunnel
├── database/db.py            All MySQL operations
├── datasets/                 Captured biometric data
├── models/                   Persisted ML model
├── templates/                HTML pages
├── static/                   CSS, Mantra client, capture and scoring widgets
└── tests/                    Unit tests
```

---

## Authentication Pipeline

```
Aadhaar lookup → duplicate-vote check → fingerprint verification
      → face verification → voice verification
      → per-modality gates → ML prediction → weighted score fusion
      → email OTP (2FA) → authenticated ballot session → sealed vote
```

A vote is recorded atomically with a database row lock and a unique voter
constraint, so concurrent duplicate submissions cannot both succeed.

### Live capture scores

Each biometric card shows a percentage as soon as its capture completes.
`POST /api/biometric/score` accepts `modality` (`face`, `fingerprint`, `voice`),
`mode` (`authenticate` or `register`), an optional `aadhaar`, and the usual
capture fields. Authentication returns a 1:1 score against the voter's enrolled
template. Registration returns the closest 1:N similarity against existing
voters (and flags the duplicate gate) because the new voter has no template yet.

---

## Fingerprint Modes

- **Default:** simulated matching (ORB descriptors, no hardware required).
- **Physical sensor:** set `FINGERPRINT_HARDWARE=1` and configure
  `FINGERPRINT_SERIAL_PORT` in `.env`.
- **Mantra MFS110:** the app prefers the bitmap-capable Mantra Client Service
  (port 8004) and falls back to the UIDAI RD Service. Encrypted PID payloads are
  converted into deterministic per-voter templates so duplicate detection still
  works when no bitmap is available.
