"""Fingerprint enrolment and matching.

Two backends are supported:

* ``HARDWARE = True``  - ZFM/R305 sensor via ``pyfingerprint``.
* ``HARDWARE = False`` - SIFT/ORB computer-vision matcher (default).

Every template carries the feature engine that produced it (``sift`` or
``orb``). Descriptors from different engines live in different spaces, so a
cross-engine comparison fails closed instead of silently producing nonsense
matches. Legacy templates are accepted and their engine is inferred from the
descriptor dtype.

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
    FINGERPRINT_MIN_CONTRAST,
    FINGERPRINT_MIN_COHERENCE,
    FINGERPRINT_MIN_DESCRIPTORS,
    FINGERPRINT_MIN_AUTH_INLIERS,
    FINGERPRINT_MIN_SIZE,
    FINGERPRINT_THRESHOLD,
    settings,
)
from modules.common import (
    load_grayscale_image,
    mask_aadhaar,
    matches_claimed,
    normalize_aadhaar,
    safe_unpickle,
)

# Set to True only when a physical sensor is connected over USB/serial.
HARDWARE = settings.fingerprint_hardware
SERIAL_PORT = settings.fingerprint_serial_port

# Allows deployments to temporarily bypass fingerprint checks (e.g. demos).
FINGERPRINT_DISABLED = False

DUPLICATE_CHECK_THRESHOLD = FINGERPRINT_DUPLICATE_THRESHOLD

ENGINE_SIFT = "sift"
ENGINE_ORB = "orb"
_TEMPLATE_VERSION = 2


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
    """Extracts keypoints/descriptors and reports which engine produced them."""
    if image is None:
        return None, None, None

    try:
        keypoints, descriptors = cv2.SIFT_create(nfeatures=1500).detectAndCompute(
            image, None
        )
        if descriptors is not None and len(descriptors):
            return _keypoint_tuples(keypoints), descriptors, ENGINE_SIFT
    except Exception as error:  # pragma: no cover - OpenCV build dependent
        print(f"[FP SIFT WARN] {error}; falling back to ORB")

    keypoints, descriptors = cv2.ORB_create(nfeatures=1200).detectAndCompute(
        image, None
    )
    if descriptors is not None and len(descriptors):
        return _keypoint_tuples(keypoints), descriptors, ENGINE_ORB
    return None, None, None


def _infer_engine(descriptors) -> Optional[str]:
    """Infers the feature engine from a descriptor matrix."""
    if descriptors is None:
        return None
    try:
        dtype = getattr(descriptors, "dtype", None)
        shape = getattr(descriptors, "shape", ())
    except Exception:
        return None
    if dtype == np.float32:
        return ENGINE_SIFT
    if dtype == np.uint8:
        return ENGINE_ORB
    return None


def _keypoint_tuples(keypoints) -> List[Tuple[float, float, float, float]]:
    return [(point.pt[0], point.pt[1], point.size, point.angle) for point in keypoints]


def _orientation_coherence(image: np.ndarray, block: int = 16) -> float:
    """Median per-block gradient structure-tensor coherence.

    Fingerprint ridges produce a strong, locally consistent orientation; sensor
    noise, a blank platen, or a smeared scan does not. The score is a cheap
    quality proxy used to reject unusable captures before they become templates.
    """
    gray = image.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    jxx = cv2.GaussianBlur(gx * gx, (5, 5), 0)
    jyy = cv2.GaussianBlur(gy * gy, (5, 5), 0)
    jxy = cv2.GaussianBlur(gx * gy, (5, 5), 0)

    trace = jxx + jyy
    difference = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coherence = np.divide(
        difference, np.maximum(trace, 1e-6), out=np.zeros_like(trace), where=trace > 1e-3
    )

    height, width = coherence.shape
    samples = []
    for y in range(0, height - block + 1, block):
        for x in range(0, width - block + 1, block):
            if float(np.mean(trace[y : y + block, x : x + block])) < 5.0:
                continue
            samples.append(float(np.mean(coherence[y : y + block, x : x + block])))

    if not samples:
        return 0.0
    return float(np.median(samples))


def _quality_report(image: np.ndarray, descriptors) -> Tuple[bool, str]:
    """Returns ``(ok, reason)`` for a would-be enrolment image."""
    height, width = image.shape[:2]
    if min(height, width) < FINGERPRINT_MIN_SIZE:
        return (
            False,
            f"Scan is too small ({width}x{height}); "
            f"need at least {FINGERPRINT_MIN_SIZE}px on the short side.",
        )

    contrast = float(image.std())
    if contrast < FINGERPRINT_MIN_CONTRAST:
        return (
            False,
            f"Scan contrast is too low ({contrast:.1f}); the platen may be empty.",
        )

    descriptor_count = 0 if descriptors is None else len(descriptors)
    if descriptor_count < FINGERPRINT_MIN_DESCRIPTORS:
        return (
            False,
            f"Only {descriptor_count} ridge features found; "
            "press the finger firmly and scan again.",
        )

    coherence = _orientation_coherence(image)
    if coherence < FINGERPRINT_MIN_COHERENCE:
        return (
            False,
            f"Ridge pattern is not clear enough (coherence {coherence:.2f}); "
            "clean the sensor and scan again.",
        )

    return True, "ok"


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
        stored = safe_unpickle(stored_bytes, label="fingerprint template")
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


def extract_fingerprint_template(image_input=None, nm_points=None, q_score=None) -> Optional[dict]:
    """Extracts features from an image and returns a single finger template dict."""
    image = _load_image(image_input)
    if image is None:
        return None

    keypoints, descriptors, engine = _extract_biometric_features(image)
    if descriptors is None or engine is None:
        return None

    accepted, reason = _quality_report(image, descriptors)
    if not accepted:
        print(f"[FP] Quality check note: {reason}")
        if len(descriptors) < 15:
            return None

    return {
        "version": _TEMPLATE_VERSION,
        "engine": engine,
        "descriptors": descriptors,
        "keypoints": keypoints,
        "shape": image.shape,
        "nm_points": _coerce_int(nm_points, 55),
        "q_score": _coerce_float(q_score, 80.0),
    }


def enroll_dual_fingerprints(
    thumb_input=None,
    index_input=None,
    thumb_nm=None,
    thumb_q=None,
    index_nm=None,
    index_q=None,
) -> Optional[bytes]:
    """Enrolls both Thumb and Index fingers into a unified multi-finger template."""
    os.makedirs(FINGERPRINT_DIR, exist_ok=True)
    thumb_tmpl = extract_fingerprint_template(thumb_input, thumb_nm, thumb_q) if thumb_input else None
    index_tmpl = extract_fingerprint_template(index_input, index_nm, index_q) if index_input else None

    if thumb_tmpl is None and index_tmpl is None:
        print("[FP ERROR] Neither Thumb nor Index fingerprint could be enrolled.")
        return None

    if thumb_tmpl is not None and index_tmpl is None:
        print("[FP] Single finger enrolled (Thumb).")
        return pickle.dumps(thumb_tmpl)

    if index_tmpl is not None and thumb_tmpl is None:
        print("[FP] Single finger enrolled (Index).")
        return pickle.dumps(index_tmpl)

    bundle = {
        "version": _TEMPLATE_VERSION,
        "multi_finger": True,
        "fingers": {
            "thumb": thumb_tmpl,
            "index": index_tmpl,
        },
        "nm_points": (thumb_tmpl["nm_points"] + index_tmpl["nm_points"]) // 2,
        "q_score": (thumb_tmpl["q_score"] + index_tmpl["q_score"]) / 2.0,
    }
    print(
        f"[FP] Dual-Fingerprint enrolled successfully "
        f"(Thumb: {len(thumb_tmpl['descriptors'])} desc, Index: {len(index_tmpl['descriptors'])} desc)."
    )
    return pickle.dumps(bundle)


def _sim_enroll(image_input=None, nm_points=None, q_score=None):
    os.makedirs(FINGERPRINT_DIR, exist_ok=True)
    image = _load_image(image_input)
    if image is None:
        print("[FP ERROR] No fingerprint scan or image provided for enrolment.")
        return None

    keypoints, descriptors, engine = _extract_biometric_features(image)
    if descriptors is None or engine is None:
        print("[FP ERROR] Could not extract features from fingerprint image.")
        return None

    accepted, reason = _quality_report(image, descriptors)
    if not accepted:
        print(f"[FP] Rejected capture: {reason}")
        return None

    data = {
        "version": _TEMPLATE_VERSION,
        "engine": engine,
        "descriptors": descriptors,
        "keypoints": keypoints,
        "shape": image.shape,
        "nm_points": _coerce_int(nm_points, 55),
        "q_score": _coerce_float(q_score, 80.0),
    }
    print(
        f"[FP] Fingerprint enrolled successfully "
        f"({len(descriptors)} {engine} descriptors, {data['nm_points']} minutiae points)."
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
    """Matches two descriptor sets using Lowe's ratio test + RANSAC homography.

    Comparisons across different feature engines (SIFT vs ORB) return a zero
    score: their descriptor spaces are unrelated, so a "match" would be noise.
    """
    if not isinstance(stored_data, dict) or not isinstance(live_data, dict):
        return 0.0, False

    descriptors_a = stored_data.get("descriptors")
    descriptors_b = live_data.get("descriptors")
    keypoints_a = stored_data.get("keypoints", []) or []
    keypoints_b = live_data.get("keypoints", []) or []

    if (
        descriptors_a is None
        or descriptors_b is None
        or len(descriptors_a) < 5
        or len(descriptors_b) < 5
        or not keypoints_a
        or not keypoints_b
    ):
        return 0.0, False

    stored_engine = stored_data.get("engine") or _infer_engine(descriptors_a)
    live_engine = live_data.get("engine") or _infer_engine(descriptors_b)
    if stored_engine is None or live_engine is None:
        return 0.0, False
    if stored_engine != live_engine:
        print(
            f"[FP] Feature engine mismatch (stored={stored_engine}, "
            f"live={live_engine}); comparison refused."
        )
        return 0.0, False
    if getattr(descriptors_a, "shape", (0, 0))[1:] != getattr(
        descriptors_b, "shape", (0, 0)
    )[1:]:
        print("[FP] Descriptor dimension mismatch; comparison refused.")
        return 0.0, False

    norm_type = (
        cv2.NORM_L2 if descriptors_a.dtype == np.float32 else cv2.NORM_HAMMING
    )
    try:
        matches = cv2.BFMatcher(norm_type).knnMatch(
            descriptors_a, descriptors_b, k=2
        )
    except cv2.error as error:
        print(f"[FP ERROR] Descriptor matching failed: {error}")
        return 0.0, False

    good = []
    for pair in matches:
        if len(pair) == 2:
            first, second = pair
            if first.distance < 0.75 * second.distance:
                good.append(first)
        elif len(pair) == 1 and float(pair[0].distance) < 60:
            good.append(pair[0])

    inliers = _ransac_inliers(good, keypoints_a, keypoints_b)
    good_count = len(good)
    inlier_ratio = inliers / good_count if good_count else 0.0
    match_ratio = inliers / min(len(descriptors_a), len(descriptors_b))

    # A handful of geometric inliers is not evidence of a match. Without this
    # floor a weak 10-inlier coincidence can score above the 50% gate purely
    # from the calibrated curve.
    if inliers < FINGERPRINT_MIN_AUTH_INLIERS:
        return 0.0, False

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
    """Maps geometric match statistics to a calibrated 0-100 score.

    Calibration targets:
    - Unrelated fingerprints: typically 0-12 RANSAC inliers  -> score < 40%
    - Partial match / same finger class: 15-25 inliers       -> score 45-65%
    - Genuine same finger: 30+ inliers, high inlier_ratio    -> score 70-95%
    """
    if inliers >= 40 and inlier_ratio >= 0.40:
        score = 85.0 + min(10.0, (inliers - 40) * 0.25) + (inlier_ratio * 5.0)
    elif inliers >= 30 and inlier_ratio >= 0.30:
        score = min(87.0, 70.0 + (inliers - 30) * 1.2 + (inlier_ratio * 10.0))
    elif inliers >= 20 and inlier_ratio >= 0.22:
        score = min(72.0, 50.0 + (inliers - 20) * 1.5 + (inlier_ratio * 10.0))
    elif inliers >= 12 and inlier_ratio >= 0.15:
        score = min(52.0, 30.0 + (inliers - 12) * 2.2)
    else:
        score = min(28.0, max(5.0, inliers * 2.0 + match_ratio * 15.0))
    return round(score, 1)


def _sim_verify(stored_bytes, image_input=None):
    try:
        stored = _load_template(stored_bytes)
        if stored is None:
            return False, 0.0
        if stored.get("disabled"):
            print(
                "[FP] Stored placeholder has no enrolled fingerprint; "
                "verification fails closed."
            )
            return False, 0.0

        image = _load_image(image_input)
        if image is None:
            print("[FP] No live fingerprint image or scan provided for verification.")
            return False, 0.0

        keypoints, descriptors, engine = _extract_biometric_features(image)
        if descriptors is None or engine is None:
            return False, 0.0

        live_data = {
            "engine": engine,
            "descriptors": descriptors,
            "keypoints": keypoints,
            "shape": image.shape,
        }

        # Multi-finger authentication: voter passes if EITHER enrolled finger matches
        if stored.get("multi_finger") and "fingers" in stored:
            best_score = 0.0
            best_auth = False
            for f_name, f_tmpl in stored["fingers"].items():
                if f_tmpl and "descriptors" in f_tmpl:
                    score, authenticated = _match_templates(f_tmpl, live_data)
                    if score > best_score:
                        best_score = score
                        best_auth = authenticated
            print(
                f"[FP] Dual-Finger Live Verification Score: {best_score}% | Authenticated: {best_auth}"
            )
            return best_auth, best_score

        if "descriptors" not in stored:
            return False, 0.0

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


def enroll_fingerprint(
    image_input=None,
    nm_points=None,
    q_score=None,
    thumb_input=None,
    index_input=None,
):
    """Enrols a fingerprint (single or dual-finger) and returns serialized bytes for storage."""
    if FINGERPRINT_DISABLED:
        print("[FP] Fingerprint module disabled; using placeholder template.")
        return pickle.dumps({"disabled": True})
    if HARDWARE:
        return _hw_enroll()
    if thumb_input or index_input:
        return enroll_dual_fingerprints(
            thumb_input=thumb_input,
            index_input=index_input,
            thumb_nm=nm_points,
            thumb_q=q_score,
            index_nm=nm_points,
            index_q=q_score,
        )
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
    """Deserialises a stored template through the allow-listed unpickler."""
    if value is None:
        return None
    try:
        template = safe_unpickle(value, label="fingerprint template")
    except Exception as error:
        print(f"[FP] Could not unpickle fingerprint template: {error}")
        return None
    if isinstance(template, dict) and template.get("disabled"):
        return None
    if not isinstance(template, (dict, list, tuple)):
        return None
    if isinstance(template, dict):
        if template.get("multi_finger") and "fingers" in template:
            for f_tmpl in template["fingers"].values():
                if isinstance(f_tmpl, dict) and "descriptors" in f_tmpl:
                    f_tmpl.setdefault(
                        "engine", _infer_engine(f_tmpl.get("descriptors"))
                    )
        elif "descriptors" in template:
            template.setdefault(
                "engine", _infer_engine(template.get("descriptors"))
            )
    return template


def _get_template_from_input(image_input):
    """Converts raw images/serialized templates into ``(data, serialized_bytes)``."""
    if image_input is None:
        return None, None

    if isinstance(image_input, (bytes, bytearray)):
        try:
            template = safe_unpickle(image_input, label="fingerprint template")
            if isinstance(template, dict):
                if template.get("multi_finger") and "fingers" in template:
                    for f_tmpl in template["fingers"].values():
                        if isinstance(f_tmpl, dict) and "descriptors" in f_tmpl:
                            f_tmpl.setdefault(
                                "engine", _infer_engine(f_tmpl.get("descriptors"))
                            )
                    return template, bytes(image_input)
                if "descriptors" in template:
                    template.setdefault(
                        "engine", _infer_engine(template.get("descriptors"))
                    )
                    return template, bytes(image_input)
        except Exception:
            pass

    if isinstance(image_input, dict):
        if image_input.get("multi_finger") or "descriptors" in image_input:
            return image_input, pickle.dumps(image_input)

    image = _load_image(image_input)
    if image is None:
        return None, None

    keypoints, descriptors, engine = _extract_biometric_features(image)
    if descriptors is None or engine is None:
        return None, None

    live_data = {
        "engine": engine,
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
    if not isinstance(stored_data, dict) or not isinstance(live_data, dict):
        return 0.0

    # Both are multi-finger bundles:
    if stored_data.get("multi_finger") and live_data.get("multi_finger"):
        s_fingers = stored_data.get("fingers", {})
        l_fingers = live_data.get("fingers", {})
        best = 0.0
        for l_tmpl in l_fingers.values():
            if not l_tmpl:
                continue
            for s_tmpl in s_fingers.values():
                if not s_tmpl:
                    continue
                score, _ = _match_templates(s_tmpl, l_tmpl)
                if score > best:
                    best = score
        return best

    # Stored is multi-finger, live is single finger:
    if stored_data.get("multi_finger"):
        s_fingers = stored_data.get("fingers", {})
        best = 0.0
        for s_tmpl in s_fingers.values():
            if not s_tmpl:
                continue
            score, _ = _match_templates(s_tmpl, live_data)
            if score > best:
                best = score
        return best

    # Stored is single finger, live is multi-finger:
    if live_data.get("multi_finger"):
        l_fingers = live_data.get("fingers", {})
        best = 0.0
        for l_tmpl in l_fingers.values():
            if not l_tmpl:
                continue
            score, _ = _match_templates(stored_data, l_tmpl)
            if score > best:
                best = score
        return best

    # Both are single-finger templates:
    score, _ = _match_templates(stored_data, live_data)
    return score


def _owner_info(
    voter: Dict[str, Any], score: float, claimed_aadhaar: Optional[str] = None
) -> Dict[str, Any]:
    """Public match payload: masked Aadhaar only, no server-side identifiers."""
    return {
        "voter_id": voter.get("voter_id"),
        "name": voter.get("name", "Unknown voter"),
        "aadhaar_number": mask_aadhaar(voter.get("aadhaar_number")),
        "score": round(score, 1),
        "has_voted": bool(voter.get("has_voted", False)),
        "matches_claimed": matches_claimed(
            voter.get("aadhaar_number"), claimed_aadhaar
        ),
    }


def _best_match(
    live_data: Dict[str, Any],
    voters: Sequence[Dict[str, Any]],
    threshold: float,
    exclude_aadhaar: Optional[str] = None,
    claimed_aadhaar: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    best_voter = None
    best_score = 0.0

    for voter in voters:
        if not voter.get("fingerprint_data"):
            continue
        stored_aadhaar = normalize_aadhaar(voter.get("aadhaar_number"))
        if exclude_aadhaar and stored_aadhaar == normalize_aadhaar(exclude_aadhaar):
            continue

        stored = _load_template(voter["fingerprint_data"])
        if stored is None:
            continue

        # One corrupt or foreign-engine row must not abort the whole 1:N scan.
        try:
            score = _score_against(stored, live_data)
        except Exception as error:
            print(f"[FP] Skipping unusable template for voter {voter.get('voter_id')}: {error}")
            continue
        if score > best_score:
            best_score, best_voter = score, voter

    if best_voter is None or best_score < threshold:
        return None
    return _owner_info(best_voter, best_score, claimed_aadhaar)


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
