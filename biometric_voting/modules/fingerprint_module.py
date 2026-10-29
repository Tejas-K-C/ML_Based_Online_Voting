"""Fingerprint enrolment and matching.

Two backends are supported:

* ``HARDWARE = True``  - ZFM/R305 sensor via ``pyfingerprint``.
* ``HARDWARE = False`` - SIFT/ORB computer-vision matcher (default).

The public API is unchanged: ``enroll_fingerprint``, ``verify_fingerprint``,
``check_duplicate_fingerprint``, ``detect_fingerprint_owner``,
``find_fingerprint_owner``, and ``check_duplicate_vote``.
"""

from __future__ import annotations

import os
import pickle
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    FINGERPRINT_DIR,
    FINGERPRINT_DUPLICATE_THRESHOLD,
    FINGERPRINT_THRESHOLD,
    settings,
)
from modules.common import load_grayscale_image, mask_aadhaar

# Set to True only when a physical sensor is connected over USB/serial.
HARDWARE = settings.fingerprint_hardware
SERIAL_PORT = settings.fingerprint_serial_port

# Allows deployments to temporarily bypass fingerprint checks (e.g. demos).
FINGERPRINT_DISABLED = False

DUPLICATE_CHECK_THRESHOLD = FINGERPRINT_DUPLICATE_THRESHOLD


# ─────────────────────────────────────────────────────────────
# Image / feature extraction
# ─────────────────────────────────────────────────────────────


def _load_image(image_input):
    """Loads and enhances a fingerprint image from any supported input type."""
    image = load_grayscale_image(image_input)
    if image is None:
        return None

    height, width = image.shape[:2]
    if width > 500:
        scale = 500.0 / width
        image = cv2.resize(image, (500, int(height * scale)))

    # Bilateral filtering removes sensor noise while preserving ridge edges.
    denoised = cv2.bilateralFilter(image, d=5, sigmaColor=50, sigmaSpace=50)

    # Contrast limited adaptive histogram equalisation.
    enhanced = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8)).apply(denoised)

    # Unsharp masking to sharpen ridge endings and bifurcations.
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    return cv2.addWeighted(enhanced, 1.25, gaussian, -0.25, 0)


def _extract_biometric_features(image):
    """Extracts SIFT keypoints/descriptors, falling back to ORB."""
    if image is None:
        return None, None

    try:
        keypoints, descriptors = cv2.SIFT_create(nfeatures=1500).detectAndCompute(
            image, None
        )
        if descriptors is not None and len(descriptors):
            return _keypoint_tuples(keypoints), descriptors
    except Exception as error:  # pragma: no cover - OpenCV build dependent
        print(f"[FP SIFT WARN] {error}; falling back to ORB")

    keypoints, descriptors = cv2.ORB_create(nfeatures=1200).detectAndCompute(
        image, None
    )
    if descriptors is not None and len(descriptors):
        return _keypoint_tuples(keypoints), descriptors
    return None, None


def _keypoint_tuples(keypoints) -> List[Tuple[float, float, float, float]]:
    return [(point.pt[0], point.pt[1], point.size, point.angle) for point in keypoints]


# ─────────────────────────────────────────────────────────────
# Hardware mode (ZFM / R305)
# ─────────────────────────────────────────────────────────────


def _hw_device():
    from pyfingerprint.pyfingerprint import PyFingerprint

    device = PyFingerprint(SERIAL_PORT, 57600, 0xFFFFFFFF, 0x00000000)
    if not device.verifyPassword():
        raise ValueError("Fingerprint sensor password is wrong!")
    return device


def _hw_enroll():
    try:
        device = _hw_device()
        print("[FP] Place your finger on the sensor...")
        while not device.readImage():
            pass
        device.convertImage(0x01)

        print("[FP] Remove finger. Place the same finger again...")
        while device.readImage():
            pass
        while not device.readImage():
            pass
        device.convertImage(0x02)

        if device.compareCharacteristics() == 0:
            raise RuntimeError("Fingerprints do not match; enrolment failed.")

        device.createTemplate()
        characteristics = list(device.downloadCharacteristics(0x01))
        print("[FP] Fingerprint enrolled successfully.")
        return pickle.dumps(characteristics)
    except Exception as error:
        print(f"[FP ERROR] {error}")
        return None


def _hw_verify(stored_bytes):
    from difflib import SequenceMatcher

    try:
        stored = pickle.loads(stored_bytes)
        device = _hw_device()
        print("[FP] Place your finger for verification...")
        while not device.readImage():
            pass
        device.convertImage(0x01)
        live = list(device.downloadCharacteristics(0x01))

        score = round(SequenceMatcher(None, stored, live).ratio() * 100, 2)
        authenticated = score >= FINGERPRINT_THRESHOLD
        print(f"[FP] Score: {score} | Authenticated: {authenticated}")
        return authenticated, score
    except Exception as error:
        print(f"[FP ERROR] {error}")
        return False, 0.0


def _hw_similarity(stored, live) -> float:
    from difflib import SequenceMatcher

    return round(SequenceMatcher(None, stored, live).ratio() * 100, 2)


# ─────────────────────────────────────────────────────────────
# Computer-vision mode
# ─────────────────────────────────────────────────────────────


def _sim_enroll(image_input=None, nm_points=None, q_score=None):
    os.makedirs(FINGERPRINT_DIR, exist_ok=True)
    image = _load_image(image_input)
    if image is None:
        print("[FP ERROR] No fingerprint scan or image provided for enrolment.")
        return None

    keypoints, descriptors = _extract_biometric_features(image)
    if descriptors is None or len(descriptors) == 0:
        print("[FP ERROR] Could not extract features from fingerprint image.")
        return None

    data = {
        "descriptors": descriptors,
        "keypoints": keypoints,
        "shape": image.shape,
        "nm_points": _coerce_int(nm_points, 55),
        "q_score": _coerce_float(q_score, 80.0),
    }
    print(
        f"[FP] Fingerprint enrolled successfully "
        f"({len(descriptors)} descriptors, {data['nm_points']} minutiae points)."
    )
    return pickle.dumps(data)


def _coerce_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _match_templates(stored_data, live_data):
    """Matches two descriptor sets using Lowe's ratio test + RANSAC homography."""
    if not isinstance(stored_data, dict) or not isinstance(live_data, dict):
        return 0.0, False

    descriptors_a = stored_data.get("descriptors")
    descriptors_b = live_data.get("descriptors")
    keypoints_a = stored_data.get("keypoints", [])
    keypoints_b = live_data.get("keypoints", [])

    if (
        descriptors_a is None
        or descriptors_b is None
        or len(descriptors_a) < 5
        or len(descriptors_b) < 5
        or not keypoints_a
        or not keypoints_b
    ):
        return 0.0, False

    norm_type = (
        cv2.NORM_L2 if descriptors_a.dtype == np.float32 else cv2.NORM_HAMMING
    )
    matches = cv2.BFMatcher(norm_type).knnMatch(
        descriptors_a, descriptors_b, k=2
    )

    good = []
    for pair in matches:
        if len(pair) == 2:
            first, second = pair
            if first.distance < 0.75 * second.distance:
                good.append(first)
        elif len(pair) == 1 and pair[0].distance < 60:
            good.append(pair[0])

    inliers = _ransac_inliers(good, keypoints_a, keypoints_b)
    good_count = len(good)
    inlier_ratio = inliers / good_count if good_count else 0.0
    match_ratio = inliers / min(len(descriptors_a), len(descriptors_b))
    score = _calibrated_fingerprint_score(inliers, inlier_ratio, match_ratio)

    return score, score >= FINGERPRINT_THRESHOLD


def _ransac_inliers(matches, keypoints_a, keypoints_b) -> int:
    if len(matches) < 6:
        return 0
    try:
        source = np.float32(
            [[keypoints_a[m.queryIdx][0], keypoints_a[m.queryIdx][1]] for m in matches]
        ).reshape(-1, 1, 2)
        destination = np.float32(
            [[keypoints_b[m.trainIdx][0], keypoints_b[m.trainIdx][1]] for m in matches]
        ).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(source, destination, cv2.RANSAC, 5.0)
        return int(np.sum(mask)) if mask is not None else 0
    except Exception:
        return 0


def _calibrated_fingerprint_score(
    inliers: int, inlier_ratio: float, match_ratio: float
) -> float:
    """Maps geometric match statistics to a calibrated 0-100 score."""
    if inliers >= 25 and inlier_ratio >= 0.35:
        score = 82.0 + min(7.5, (inliers - 25) * 0.12) + (inlier_ratio * 2.0)
    elif inliers >= 15 and inlier_ratio >= 0.25:
        score = min(84.5, 75.0 + (inliers - 15) * 0.8 + (inlier_ratio * 8.0))
    elif inliers >= 10 and inlier_ratio >= 0.20:
        score = min(72.0, 52.0 + (inliers - 10) * 3.0 + (inlier_ratio * 8.0))
    elif inliers >= 7 and inlier_ratio >= 0.15:
        score = min(45.0, 28.0 + (inliers - 7) * 3.0)
    else:
        score = min(32.0, max(8.0, inliers * 3.5 + match_ratio * 30.0))
    return round(score, 1)


def _sim_verify(stored_bytes, image_input=None):
    try:
        stored = pickle.loads(stored_bytes)
        if isinstance(stored, dict) and stored.get("disabled"):
            print("[FP] Legacy disabled fingerprint entry; accepting with baseline score.")
            return True, 85.0

        if not isinstance(stored, dict) or "descriptors" not in stored:
            return False, 0.0

        image = _load_image(image_input)
        if image is None:
            print("[FP] No live fingerprint image or scan provided for verification.")
            return False, 0.0

        keypoints, descriptors = _extract_biometric_features(image)
        if descriptors is None or len(descriptors) == 0:
            return False, 0.0

        live_data = {
            "descriptors": descriptors,
            "keypoints": keypoints,
            "shape": image.shape,
        }
        score, authenticated = _match_templates(stored, live_data)
        print(
            f"[FP] Live Verification Score: {score}% | Authenticated: {authenticated}"
        )
        return authenticated, score
    except Exception as error:
        print(f"[FP ERROR] {error}")
        return False, 0.0


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────


def enroll_fingerprint(image_input=None, nm_points=None, q_score=None):
    """Enrols a fingerprint and returns serialized bytes for storage."""
    if FINGERPRINT_DISABLED:
        print("[FP] Fingerprint module disabled; using placeholder template.")
        return pickle.dumps({"disabled": True})
    if HARDWARE:
        return _hw_enroll()
    return _sim_enroll(image_input, nm_points=nm_points, q_score=q_score)


def verify_fingerprint(stored_bytes, image_input=None):
    """Verifies a fingerprint against stored bytes -> ``(authenticated, score)``."""
    if FINGERPRINT_DISABLED:
        print("[FP] Fingerprint module disabled; skipping verification.")
        return True, None
    if stored_bytes is None:
        return False, 0.0
    if HARDWARE:
        return _hw_verify(stored_bytes)
    return _sim_verify(stored_bytes, image_input)


def _load_template(value) -> Optional[Any]:
    if value is None:
        return None
    try:
        template = pickle.loads(value)
    except Exception as error:
        print(f"[FP] Could not unpickle fingerprint template: {error}")
        return None
    if isinstance(template, dict) and template.get("disabled"):
        return None
    return template if isinstance(template, (dict, list, tuple)) else None


def _get_template_from_input(image_input):
    """Converts raw images/serialized templates into ``(data, serialized_bytes)``."""
    if image_input is None:
        return None, None

    if isinstance(image_input, (bytes, bytearray)):
        try:
            template = pickle.loads(image_input)
            if isinstance(template, dict) and "descriptors" in template:
                return template, bytes(image_input)
        except Exception:
            pass

    image = _load_image(image_input)
    if image is None:
        return None, None

    keypoints, descriptors = _extract_biometric_features(image)
    if descriptors is None or len(descriptors) == 0:
        return None, None

    live_data = {
        "descriptors": descriptors,
        "keypoints": keypoints,
        "shape": image.shape,
    }
    return live_data, pickle.dumps(live_data)


def _score_against(stored_data, live_data) -> float:
    if HARDWARE:
        if isinstance(stored_data, (list, tuple)) and isinstance(live_data, (list, tuple)):
            return _hw_similarity(stored_data, live_data)
        return 0.0
    if isinstance(stored_data, dict) and isinstance(live_data, dict):
        score, _ = _match_templates(stored_data, live_data)
        return score
    return 0.0


def _owner_info(voter: Dict[str, Any], score: float) -> Dict[str, Any]:
    return {
        "voter_id": voter.get("voter_id"),
        "name": voter["name"],
        "aadhaar_number": mask_aadhaar(voter.get("aadhaar_number")),
        "raw_aadhaar": voter.get("aadhaar_number"),
        "score": round(score, 1),
        "has_voted": bool(voter.get("has_voted", False)),
    }


def _best_match(
    live_data: Dict[str, Any],
    voters: Sequence[Dict[str, Any]],
    threshold: float,
    exclude_aadhaar: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    best_voter = None
    best_score = 0.0

    for voter in voters:
        if not voter.get("fingerprint_data"):
            continue
        if (
            exclude_aadhaar
            and str(voter.get("aadhaar_number", "")).strip()
            == str(exclude_aadhaar).strip()
        ):
            continue

        stored = _load_template(voter["fingerprint_data"])
        if stored is None:
            continue

        score = _score_against(stored, live_data)
        if score > best_score:
            best_score, best_voter = score, voter

    if best_voter is None or best_score < threshold:
        return None
    return _owner_info(best_voter, best_score)


def check_duplicate_fingerprint(
    new_fp_bytes, threshold: Optional[float] = None, exclude_aadhaar: Optional[str] = None
):
    """Checks a newly enrolled fingerprint against existing registrations."""
    if FINGERPRINT_DISABLED or new_fp_bytes is None:
        return False, None

    threshold = DUPLICATE_CHECK_THRESHOLD if threshold is None else threshold
    new_data = _load_template(new_fp_bytes)
    if new_data is None:
        return False, None

    from database.db import get_all_voters_fingerprints

    match = _best_match(
        new_data,
        get_all_voters_fingerprints(),
        threshold,
        exclude_aadhaar=exclude_aadhaar,
    )
    if match:
        print(
            f"[FP SECURITY ALERT] Duplicate fingerprint detected! Matches registered "
            f"voter '{match['name']}' (Aadhaar: {match['aadhaar_number']}) with "
            f"similarity {match['score']:.1f}%"
        )
        return True, match
    return False, None


def best_fingerprint_match(
    image_input,
    threshold: float = 0.0,
    exclude_aadhaar: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Returns the closest enrolled fingerprint regardless of the duplicate gate.

    The raw scan is converted to a live template in memory and compared against
    every registered fingerprint, which is what the registration card shows.
    """
    if image_input is None:
        return None

    live_data, _ = _get_template_from_input(image_input)
    if live_data is None:
        return None

    from database.db import get_all_voters_fingerprints

    return _best_match(
        live_data,
        get_all_voters_fingerprints(),
        threshold,
        exclude_aadhaar=exclude_aadhaar,
    )


def detect_fingerprint_owner(image_input, claimed_aadhaar):
    """Detects impersonation: the print matches a registered voter other than the claimant."""
    if FINGERPRINT_DISABLED or image_input is None:
        return False, None

    live_data, live_bytes = _get_template_from_input(image_input)
    if live_data is None:
        return False, None

    is_duplicate, owner = check_duplicate_fingerprint(
        live_bytes,
        threshold=DUPLICATE_CHECK_THRESHOLD,
        exclude_aadhaar=claimed_aadhaar,
    )
    if is_duplicate:
        print(
            f"[FP SECURITY ALERT] IMPERSONATION DETECTED! Fingerprint submitted for "
            f"Aadhaar {claimed_aadhaar} belongs to '{owner['name']}' "
            f"(score: {owner['score']:.1f}%)"
        )
        return True, owner
    return False, None


def find_fingerprint_owner(image_input, threshold: Optional[float] = None):
    """Identifies which registered voter owns the supplied fingerprint."""
    if FINGERPRINT_DISABLED or image_input is None:
        return False, None

    threshold = DUPLICATE_CHECK_THRESHOLD if threshold is None else threshold
    live_data, _ = _get_template_from_input(image_input)
    if live_data is None:
        return False, None

    from database.db import get_all_voters_fingerprints

    match = _best_match(live_data, get_all_voters_fingerprints(), threshold)
    if match:
        print(
            f"[FP] Fingerprint recognized as belonging to '{match['name']}' "
            f"(Score: {match['score']:.1f}%)"
        )
        return True, match
    return False, None


def check_duplicate_vote(
    image_input, threshold: Optional[float] = None, claimed_aadhaar: Optional[str] = None
):
    """Checks whether a fingerprint belongs to a voter who has already voted."""
    if FINGERPRINT_DISABLED or image_input is None:
        return False, None

    threshold = DUPLICATE_CHECK_THRESHOLD if threshold is None else threshold
    live_data, _ = _get_template_from_input(image_input)
    if live_data is None:
        return False, None

    from database.db import get_voted_voters_fingerprints

    try:
        voters = get_voted_voters_fingerprints()
    except Exception as error:
        print(f"[FP ERROR] Error querying voted voters: {error}")
        return False, None

    match = _best_match(live_data, voters, threshold)
    if match:
        print(
            f"[FP SECURITY ALERT] Duplicate vote attempt blocked! Fingerprint matches "
            f"voter '{match['name']}' ({match['aadhaar_number']}) who has ALREADY "
            f"voted. Match score: {match['score']:.1f}%"
        )
        return True, match
    return False, None
