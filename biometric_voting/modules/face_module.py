"""Face enrolment and verification using ArcFace (InsightFace) with an
OpenCV Haar-cascade fallback.

Design notes
------------
* Templates are stored as a pickled list of L2-normalised embeddings, which
  keeps compatibility with the existing database rows.
* Every embedding carries an inferred engine (``arcface`` or ``haar``). A probe
  is never compared with a template from a different engine; the comparison
  fails closed instead of silently resizing vectors of different dimensions.
* Enrolment applies a quality gate (single face, size, sharpness, brightness)
  and never manufactures synthetic samples.
* The snapshot gate only runs when the snapshot came from a genuinely different
  frame. For a single-frame browser capture the gate is skipped rather than
  comparing a face with itself.
* Liveness is a movement heuristic and fails closed. It is not a replacement
  for a vendor liveness SDK.
"""

from __future__ import annotations

import io
import os
import pickle
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    FACE_ALLOW_HAAR_FALLBACK,
    FACE_DIR,
    FACE_DUPLICATE_THRESHOLD,
    FACE_FRAME_CONSISTENCY,
    FACE_LIVENESS_MIN_VARIANCE,
    FACE_MAX_BRIGHTNESS,
    FACE_MIN_BRIGHTNESS,
    FACE_MIN_FACE_SIZE,
    FACE_MIN_SHARPNESS,
    FACE_THRESHOLD,
    FACE_WEBCAM_MIN_CONSISTENCY,
    SNAPSHOT_GATE_THRESHOLD,
    settings,
)
from modules.common import (
    as_embedding_list,
    best_similarity,
    cosine_similarity as _cosine_similarity,
    load_color_image,
    mask_aadhaar,
    normalize_aadhaar,
    normalize_vector,
)

try:  # InsightFace is optional; the Haar-cascade fallback still works without it.
    from insightface.app import FaceAnalysis

    HAS_INSIGHTFACE = True
except ImportError:  # pragma: no cover - depends on the deployment environment
    FaceAnalysis = None  # type: ignore[assignment]
    HAS_INSIGHTFACE = False

SAMPLES_NEEDED = settings.face_samples_needed

ENGINE_ARCFACE = "arcface"
ENGINE_HAAR = "haar"
ARCFACE_EMBEDDING_SIZE = 512
HAAR_EMBEDDING_SIZE = 112 * 112

_IMAGE_MAGIC = (
    b"\xff\xd8\xff",  # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"GIF8",  # GIF
    b"BM",  # BMP
    b"RIFF",  # WebP
)

_face_app = None
_face_init_error: Optional[str] = None
_face_cascade = None
_face_lock = threading.Lock()
_cascade_lock = threading.Lock()
_engine_warning_logged = False
_legacy_haar_warned = False
_verified_face = threading.local()


# ─────────────────────────────────────────────────────────────
# Model / detector helpers
# ─────────────────────────────────────────────────────────────


def _get_face_analyzer():
    """Lazily initialises ArcFace once, with a thread-safe failure cache."""
    global _face_app, _face_init_error

    if not HAS_INSIGHTFACE:
        return None
    if _face_app is not None:
        return _face_app

    with _face_lock:
        if _face_app is not None:
            return _face_app
        if _face_init_error is not None:
            return None
        try:
            app = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection", "recognition"],
            )
            app.prepare(ctx_id=0)
            _face_app = app
        except Exception as error:  # pragma: no cover - model/runtime dependent
            _face_init_error = str(error)
            print(f"[FACE] ArcFace initialisation failed: {error}")
    return _face_app


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        with _cascade_lock:
            if _face_cascade is None:
                _face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
    return _face_cascade


def _warn_missing_engine() -> None:
    global _engine_warning_logged
    if _engine_warning_logged:
        return
    _engine_warning_logged = True
    if not HAS_INSIGHTFACE:
        print(
            "[FACE] InsightFace is not installed. Face recognition is disabled "
            "unless FACE_ALLOW_HAAR_FALLBACK=1 is set for development."
        )
    elif _face_init_error:
        print(
            "[FACE] ArcFace could not be initialised. Face recognition is "
            "disabled unless FACE_ALLOW_HAAR_FALLBACK=1 is set for development."
        )


def _infer_engine(embeddings: Sequence[np.ndarray]) -> Optional[str]:
    """Infers the feature space from the embedding dimensions."""
    dimensions = {int(np.asarray(item).size) for item in embeddings if item is not None}
    if len(dimensions) != 1:
        return None
    dimension = dimensions.pop()
    if dimension == ARCFACE_EMBEDDING_SIZE:
        return ENGINE_ARCFACE
    if dimension == HAAR_EMBEDDING_SIZE:
        return ENGINE_HAAR
    return f"unknown:{dimension}"


def _validate_embeddings(value: Any) -> List[np.ndarray]:
    """Returns finite, L2-normalised 1-D vectors, or an empty list."""
    if value is None:
        return []

    if isinstance(value, np.ndarray):
        if value.ndim == 2:
            items = list(value)
        elif value.ndim == 1:
            items = [value]
        else:
            return []
    else:
        items = as_embedding_list(value)

    embeddings: List[np.ndarray] = []
    for item in items:
        try:
            array = np.asarray(item, dtype=np.float32).flatten()
        except (TypeError, ValueError):
            return []
        if array.size == 0 or not np.all(np.isfinite(array)):
            return []
        embeddings.append(normalize_vector(array))

    if not embeddings:
        return []
    if len({item.size for item in embeddings}) != 1:
        return []
    return embeddings


def _pack_snapshot(
    embedding: np.ndarray, engine: str, independent: bool
) -> bytes:
    """Packs a snapshot with enough metadata to avoid useless comparisons."""
    return pickle.dumps(
        {
            "version": 2,
            "kind": "face-snapshot",
            "engine": engine,
            "dimension": int(embedding.size),
            "independent": bool(independent),
            "embeddings": [np.asarray(embedding, dtype=np.float32)],
        }
    )


class _TemplateUnpickler(pickle.Unpickler):
    """Unpickler restricted to plain containers and numpy numeric arrays.

    Face templates live in the database, and one duplicate-check path can also
    receive browser-supplied bytes. Unpickling is unavoidable for backward
    compatibility, so this unpickler only allows the globals a stored numeric
    template needs. A crafted pickle cannot reach ``os``, ``subprocess``, or
    ``builtins.eval``.
    """

    _ALLOWED_GLOBALS = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy", "float16"),
        ("numpy", "float32"),
        ("numpy", "float64"),
        ("numpy", "int8"),
        ("numpy", "int16"),
        ("numpy", "int32"),
        ("numpy", "int64"),
        ("numpy", "uint8"),
        ("numpy", "uint16"),
        ("numpy", "uint32"),
        ("numpy", "uint64"),
        ("numpy", "bool_"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("builtins", "list"),
        ("builtins", "dict"),
        ("builtins", "tuple"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "slice"),
        ("builtins", "complex"),
        ("collections", "OrderedDict"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(
                f"Disallowed pickle global: {module}.{name}"
            )
        return super().find_class(module, name)


def _safe_unpickle(raw: Any):
    return _TemplateUnpickler(io.BytesIO(raw)).load()


def _unpack_template(stored_bytes) -> Tuple[List[np.ndarray], Optional[str], bool]:
    """Unpacks a template/snapshot, supporting legacy pickled lists."""
    if not stored_bytes:
        return [], None, False

    try:
        value = _safe_unpickle(stored_bytes)
    except Exception as error:
        print(f"[FACE] Could not deserialize stored template: {error}")
        return [], None, False

    independent = False
    if isinstance(value, dict):
        embeddings = _validate_embeddings(value.get("embeddings"))
        engine = value.get("engine") or _infer_engine(embeddings)
        independent = bool(value.get("independent", False))
    else:
        embeddings = _validate_embeddings(value)
        engine = _infer_engine(embeddings)

    if not embeddings:
        return [], None, False
    if engine is None:
        engine = _infer_engine(embeddings)
    return embeddings, engine, independent


def _clamp_bbox(bbox, frame) -> Optional[Tuple[int, int, int, int]]:
    if bbox is None or frame is None:
        return None
    try:
        x1, y1, x2, y2 = (int(round(float(value))) for value in list(bbox)[:4])
    except (TypeError, ValueError):
        return None

    height, width = frame.shape[:2]
    x1, y1 = max(0, min(x1, width - 1)), max(0, min(y1, height - 1))
    x2, y2 = max(0, min(x2, width)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _quality_problem(frame, bbox, strict: bool) -> Optional[str]:
    """Returns a human-readable capture problem, or ``None`` when usable."""
    clamped = _clamp_bbox(bbox, frame)
    if clamped is None:
        return "face is outside the frame"
    x1, y1, x2, y2 = clamped
    width, height = x2 - x1, y2 - y1

    minimum = FACE_MIN_FACE_SIZE if strict else max(60, FACE_MIN_FACE_SIZE // 2)
    if width < minimum or height < minimum:
        return f"face too small ({width}x{height}, need {minimum}px)"

    if not strict:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return "empty face crop"

    sharpness = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    if sharpness < FACE_MIN_SHARPNESS:
        return f"face is blurry (sharpness {sharpness:.1f})"

    brightness = float(crop.mean())
    if not FACE_MIN_BRIGHTNESS <= brightness <= FACE_MAX_BRIGHTNESS:
        return f"bad lighting (brightness {brightness:.1f})"
    return None


def _analyze_face_arcface(frame, strict_quality: bool):
    analyzer = _get_face_analyzer()
    if analyzer is None:
        return None

    try:
        faces = analyzer.get(frame, max_num=2)
    except Exception as error:  # pragma: no cover - model/runtime dependent
        print(f"[FACE] Face analysis failed: {error}")
        return None

    if not faces:
        return None
    if len(faces) > 1:
        print("[FACE] Rejected capture: more than one face in frame.")
        return None

    face = faces[0]
    embedding = getattr(face, "embedding", None)
    if embedding is None:
        return None

    bbox = _clamp_bbox(face.bbox, frame)
    if bbox is None:
        return None
    problem = _quality_problem(frame, bbox, strict_quality)
    if problem is not None:
        print(f"[FACE] Rejected capture: {problem}.")
        return None

    return (
        normalize_vector(np.asarray(embedding, dtype=np.float32)),
        np.array(bbox, dtype=int),
        ENGINE_ARCFACE,
    )


def _analyze_face_haar(frame, strict_quality: bool):
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        minimum = max(60, FACE_MIN_FACE_SIZE // 2)
        faces = _get_face_cascade().detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(minimum, minimum),
        )
    except Exception as error:  # pragma: no cover - OpenCV runtime dependent
        print(f"[FACE] Haar detection failed: {error}")
        return None

    if len(faces) == 0:
        return None
    if len(faces) > 1:
        print("[FACE] Rejected capture: more than one face in frame.")
        return None

    x, y, width, height = (int(value) for value in faces[0])
    bbox = (x, y, x + width, y + height)
    problem = _quality_problem(frame, bbox, strict_quality)
    if problem is not None:
        print(f"[FACE] Rejected capture: {problem}.")
        return None

    crop = cv2.resize(gray[y : y + height, x : x + width], (112, 112))
    return normalize_vector(crop), np.array(bbox, dtype=int), ENGINE_HAAR


def _analyze_face(
    frame, strict_quality: bool = False, engine: Optional[str] = None
):
    """Returns ``(embedding, bbox, engine)`` for exactly one usable face.

    ``engine`` can force the feature space of a stored template. This is how
    legacy Haar-enrolled voters keep working after InsightFace is installed:
    the probe is generated with the same engine as the template instead of
    being compared across incompatible feature spaces.
    """
    if frame is None:
        return None

    if engine == ENGINE_HAAR:
        global _legacy_haar_warned
        if not _legacy_haar_warned:
            _legacy_haar_warned = True
            print(
                "[FACE] Using the legacy Haar feature space for an existing "
                "template. Re-enrol this voter to upgrade to ArcFace."
            )
        return _analyze_face_haar(frame, strict_quality)

    if engine == ENGINE_ARCFACE:
        return _analyze_face_arcface(frame, strict_quality)

    if _get_face_analyzer() is not None:
        return _analyze_face_arcface(frame, strict_quality)

    if not FACE_ALLOW_HAAR_FALLBACK:
        _warn_missing_engine()
        return None
    return _analyze_face_haar(frame, strict_quality)


def _detect_face_boxes(frame) -> List[Tuple[int, int, int, int]]:
    """Returns all usable face boxes, using the same engine as encoding."""
    analyzer = _get_face_analyzer()
    if analyzer is not None:
        try:
            faces = analyzer.get(frame, max_num=3)
        except Exception:  # pragma: no cover - model/runtime dependent
            return []
        boxes = []
        for face in faces:
            clamped = _clamp_bbox(getattr(face, "bbox", None), frame)
            if clamped is not None:
                boxes.append(clamped)
        return boxes

    if not FACE_ALLOW_HAAR_FALLBACK:
        return []

    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        faces = _get_face_cascade().detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
    except Exception:  # pragma: no cover - OpenCV runtime dependent
        return []
    return [
        (int(x), int(y), int(x + width), int(y + height))
        for x, y, width, height in faces
    ]


def _detect_face(gray_frame):
    """Returns a resized ``(face_roi, bbox)`` tuple, or ``None`` when no face is found."""
    faces = _get_face_cascade().detectMultiScale(
        gray_frame, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60)
    )
    if len(faces) == 0:
        return None
    x, y, width, height = max(faces, key=lambda rect: rect[2] * rect[3])
    roi = gray_frame[y : y + height, x : x + width]
    return cv2.resize(roi, (150, 150)), (int(x), int(y), int(x + width), int(y + height))


def _get_face_embedding(frame) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Backwards-compatible ``(embedding, bbox)`` wrapper around ``_analyze_face``."""
    result = _analyze_face(frame, strict_quality=False)
    if result is None:
        return None, None
    embedding, bbox, _ = result
    return embedding, bbox


def _calibrate_face_score(cos_sim: float) -> float:
    """Maps an ArcFace cosine similarity in [-1, 1] to a 0-100 confidence score."""
    if cos_sim <= 0:
        return 0.0
    if cos_sim < 0.25:
        return round(float(cos_sim / 0.25 * 40.0), 2)
    if cos_sim < 0.40:
        return round(float(40.0 + (cos_sim - 0.25) / 0.15 * 25.0), 2)
    if cos_sim < 0.70:
        return round(float(65.0 + (cos_sim - 0.40) / 0.30 * 30.0), 2)
    return round(float(min(100.0, 95.0 + (cos_sim - 0.70) / 0.30 * 5.0)), 2)


def _check_liveness(frames_list: Sequence[np.ndarray], num_frames: int = 10):
    """Movement heuristic. Fails closed when there is not enough evidence.

    This is intentionally conservative: fewer than ``num_frames`` frames, fewer
    than three usable faces, or multiple faces in a frame all mean "not live".
    It still does not detect a moving/replayed video; use a real liveness SDK
    for that.
    """
    if len(frames_list) < num_frames:
        return False, 0.0

    indices = np.linspace(0, len(frames_list) - 1, num_frames, dtype=int)
    positions, sizes = [], []
    for index in indices:
        frame = frames_list[int(index)]
        boxes = _detect_face_boxes(frame)
        if len(boxes) != 1:
            continue
        x1, y1, x2, y2 = boxes[0]
        positions.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
        sizes.append((x2 - x1, y2 - y1))

    minimum_detections = max(3, num_frames // 2)
    if len(positions) < minimum_detections:
        return False, 0.0

    variance = float(np.var(np.array(positions, dtype=float))) + float(
        np.var(np.array(sizes, dtype=float))
    )
    return variance >= FACE_LIVENESS_MIN_VARIANCE, round(variance, 2)


# ─────────────────────────────────────────────────────────────
# Thread-local last verified embedding
# ─────────────────────────────────────────────────────────────


def get_last_verified_face_embedding():
    """Returns the last *successfully authenticated* face embedding for this thread."""
    value = getattr(_verified_face, "embedding", None)
    return None if value is None else np.copy(value)


def _remember_verified(embedding) -> None:
    if embedding is not None:
        _verified_face.embedding = np.copy(embedding)


# ─────────────────────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────────────────────


def _safe_slug(value: Any, fallback: str = "voter") -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "")).strip("_")
    return slug[:80] or fallback


def capture_face_encoding(
    voter_name: str = "voter", image_input=None, allow_webcam: bool = True
):
    """Captures registration embeddings and a verification snapshot.

    Returns ``(encoding_bytes, snapshot_bytes)`` or ``(None, None)`` on failure.
    Set ``allow_webcam=False`` for browser flows so a missing upload fails fast
    instead of opening a camera on the server.
    """
    os.makedirs(FACE_DIR, exist_ok=True)

    result = _capture_from_image_input(voter_name, image_input)
    if result is not None:
        return result

    if not allow_webcam:
        return None, None

    return _capture_from_webcam(voter_name)


def _capture_from_image_input(voter_name: str, image_input):
    if image_input is None:
        return None

    inputs = (
        list(image_input)
        if isinstance(image_input, (list, tuple))
        else [image_input]
    )
    inputs = inputs[: max(SAMPLES_NEEDED, 1)]

    embeddings: List[np.ndarray] = []
    engine: Optional[str] = None
    snapshot_embedding: Optional[np.ndarray] = None

    for item in inputs:
        frame = _load_face_frame(item)
        if frame is None:
            continue
        analysis = _analyze_face(frame, strict_quality=True)
        if analysis is None:
            continue

        embedding, bbox, frame_engine = analysis
        if engine is None:
            engine = frame_engine
        elif frame_engine != engine:
            print("[FACE] Rejected capture: mixed face engines.")
            return None

        if embeddings and best_similarity([embedding], embeddings) < FACE_FRAME_CONSISTENCY:
            print("[FACE] Rejected capture: multiple identities in one enrolment.")
            return None

        embeddings.append(embedding)
        snapshot_embedding = embedding
        if len(embeddings) == 1:
            _save_verification_crop(voter_name, frame, bbox)

    if not embeddings or engine is None:
        return None

    independent = len(embeddings) > 1
    encoding_bytes = pickle.dumps(embeddings)
    snapshot_bytes = _pack_snapshot(
        snapshot_embedding if snapshot_embedding is not None else embeddings[0],
        engine,
        independent,
    )
    print(
        f"[FACE] Registration extracted {len(embeddings)} real sample(s) "
        f"using the {engine} engine."
    )
    return encoding_bytes, snapshot_bytes


def _save_verification_crop(voter_name: str, frame, bbox) -> None:
    if bbox is None:
        return
    clamped = _clamp_bbox(bbox, frame)
    if clamped is None:
        return
    try:
        x1, y1, x2, y2 = clamped
        face_crop = frame[y1:y2, x1:x2]
        if not face_crop.size:
            return
        path = os.path.join(
            FACE_DIR, f"face_{_safe_slug(voter_name)}_verification.jpg"
        )
        if not cv2.imwrite(path, face_crop):
            print(f"[FACE] Could not write verification crop: {path}")
    except Exception as error:  # pragma: no cover - best-effort snapshot only
        print(f"[FACE] Could not save verification crop: {error}")


def discard_verification_crop(voter_name: str) -> None:
    """Removes a crop written by a capture that was later rejected."""
    path = os.path.join(
        FACE_DIR, f"face_{_safe_slug(voter_name)}_verification.jpg"
    )
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError as error:  # pragma: no cover - best-effort cleanup
        print(f"[FACE] Could not remove rejected verification crop: {error}")


def _capture_from_webcam(voter_name: str):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        cap.release()
        print("[FACE] Could not open the server webcam.")
        return None, None

    print(f"[FACE] Press 'S' to capture face sample. Need {SAMPLES_NEEDED} samples.")

    embeddings: List[np.ndarray] = []
    engine: Optional[str] = None
    verification_embedding = None
    snapshot_face = None

    try:
        while len(embeddings) < SAMPLES_NEEDED:
            ok, frame = cap.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = _detect_face(gray)
            if result:
                _, (x, y, width, height) = result
                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Press 'S' to capture  [{len(embeddings)}/{SAMPLES_NEEDED}]",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "No face detected - adjust lighting",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Face Registration", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("s") and result:
                analysis = _analyze_face(frame, strict_quality=True)
                if analysis is None:
                    continue
                embedding, bbox, frame_engine = analysis
                if engine is None:
                    engine = frame_engine
                elif frame_engine != engine:
                    print("[FACE] Sample uses a different face engine; ignored.")
                    continue
                if embeddings and (
                    best_similarity([embedding], embeddings) < FACE_FRAME_CONSISTENCY
                ):
                    print("[FACE] Sample does not match the first sample; ignored.")
                    continue

                embeddings.append(embedding)
                x1, y1, x2, y2 = bbox
                face_roi = frame[y1:y2, x1:x2]
                if face_roi.size:
                    cv2.imwrite(
                        os.path.join(
                            FACE_DIR,
                            f"face_{_safe_slug(voter_name)}_sample{len(embeddings)}.jpg",
                        ),
                        face_roi,
                    )
                print(f"[FACE] Sample {len(embeddings)}/{SAMPLES_NEEDED} captured.")
            elif key == ord("q"):
                return None, None

        if len(embeddings) < SAMPLES_NEEDED or engine is None:
            return None, None

        for _ in range(60):
            ok, frame = cap.read()
            if not ok:
                break
            analysis = _analyze_face(frame, strict_quality=False)
            if analysis is None:
                continue
            embedding, bbox, frame_engine = analysis
            if frame_engine != engine:
                continue
            verification_embedding = embedding
            x1, y1, x2, y2 = bbox
            candidate = frame[y1:y2, x1:x2]
            if candidate.size:
                snapshot_face = candidate
            break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    independent = verification_embedding is not None
    if verification_embedding is None:
        verification_embedding = embeddings[0]

    if snapshot_face is not None:
        try:
            cv2.imwrite(
                os.path.join(
                    FACE_DIR,
                    f"face_{_safe_slug(voter_name)}_verification.jpg",
                ),
                snapshot_face,
            )
        except Exception as error:  # pragma: no cover - best-effort snapshot only
            print(f"[FACE] Could not save verification crop: {error}")

    return (
        pickle.dumps(embeddings),
        _pack_snapshot(verification_embedding, engine, independent),
    )


# ─────────────────────────────────────────────────────────────
# Authentication
# ─────────────────────────────────────────────────────────────


def _load_face_frame(image_input):
    return load_color_image(image_input)


def _deserialize_embeddings(stored_bytes) -> List[np.ndarray]:
    embeddings, _, _ = _unpack_template(stored_bytes)
    return embeddings


def _snapshot_gate(
    embedding,
    snapshot_embedding,
    snapshot_engine: Optional[str] = None,
    stored_engine: Optional[str] = None,
    independent: bool = False,
):
    """Compares against a separate enrolment frame when one exists.

    A single-frame enrolment stores the same embedding as the template, so
    comparing it would just repeat gate 1. The effective threshold is clamped
    to ``FACE_THRESHOLD`` so a genuine score in the 60-65 band is not rejected
    by an accidentally stricter snapshot gate.
    """
    if snapshot_embedding is None or not independent:
        return True, None
    if (
        snapshot_engine is not None
        and stored_engine is not None
        and snapshot_engine != stored_engine
    ):
        print("[FACE] Snapshot engine mismatch; failing the snapshot gate.")
        return False, None

    score = _calibrate_face_score(
        _cosine_similarity(embedding, snapshot_embedding)
    )
    threshold = min(float(SNAPSHOT_GATE_THRESHOLD), float(FACE_THRESHOLD))
    return score >= threshold, score


def _verification_result(
    authenticated: bool, score: float, embedding, return_embedding: bool
):
    if return_embedding:
        return authenticated, round(score, 2), embedding
    return authenticated, round(score, 2)


def compare_faces(
    stored_bytes,
    snapshot_bytes=None,
    frames_to_check: int = 30,
    check_snapshot: bool = True,
    image_input=None,
    return_embedding: bool = False,
):
    """Compares a live face (image or webcam) against stored registration samples.

    Returns ``(authenticated, score)`` or ``(authenticated, score, live_embedding)``.
    A comparison across different embedding engines fails closed with score 0.
    """
    stored_embeddings, stored_engine, _ = _unpack_template(stored_bytes)
    if not stored_embeddings or stored_engine is None:
        return _verification_result(False, 0.0, None, return_embedding)

    snap_embedding = None
    snap_engine = None
    snap_independent = False
    if check_snapshot and snapshot_bytes is not None:
        snapshots, snap_engine, snap_independent = _unpack_template(snapshot_bytes)
        snap_embedding = snapshots[0] if snapshots else None

    if image_input is not None:
        return _compare_single_image(
            image_input,
            stored_embeddings,
            stored_engine,
            snap_embedding,
            snap_engine,
            snap_independent,
            check_snapshot,
            return_embedding,
        )

    return _compare_webcam(
        stored_embeddings,
        stored_engine,
        snap_embedding,
        snap_engine,
        snap_independent,
        frames_to_check,
        check_snapshot,
        return_embedding,
    )


def _compare_single_image(
    image_input,
    stored_embeddings,
    stored_engine,
    snap_embedding,
    snap_engine,
    snap_independent,
    check_snapshot,
    return_embedding,
):
    frames: List[np.ndarray] = []
    if isinstance(image_input, (list, tuple)):
        for item in image_input:
            frame = _load_face_frame(item)
            if frame is not None:
                frames.append(frame)
    else:
        frame = _load_face_frame(image_input)
        if frame is not None:
            frames.append(frame)

    if not frames:
        print("[FACE] Could not load or decode input face frame.")
        return _verification_result(False, 0.0, None, return_embedding)

    analyses = []
    for frame in frames:
        analysis = _analyze_face(
            frame, strict_quality=False, engine=stored_engine
        )
        if analysis is not None:
            analyses.append(analysis)

    if not analyses:
        print("[FACE] No face detected in the provided image.")
        return _verification_result(False, 0.0, None, return_embedding)

    if any(engine != stored_engine for _, _, engine in analyses):
        print(
            f"[FACE] Face engine mismatch (stored={stored_engine}); "
            "comparison refused."
        )
        return _verification_result(False, 0.0, None, return_embedding)

    live_embedding, _, _ = max(
        analyses,
        key=lambda item: best_similarity([item[0]], stored_embeddings),
    )
    score = _calibrate_face_score(
        best_similarity([live_embedding], stored_embeddings)
    )

    # A multi-frame capture can be checked for movement. A single browser
    # snapshot cannot, and that limitation is logged rather than hidden.
    if len(frames) >= 3:
        is_live, variance = _check_liveness(
            frames, num_frames=min(10, len(frames))
        )
        if not is_live:
            print(
                f"[FACE] Liveness check failed (variance {variance:.2f}); "
                "authentication denied."
            )
            return _verification_result(
                False, score, live_embedding, return_embedding
            )
    elif len(frames) == 1:
        print("[FACE] Single-image verification: liveness challenge not evaluated.")

    gate1 = score >= FACE_THRESHOLD
    gate2 = True
    if check_snapshot and snap_embedding is not None:
        gate2, snapshot_score = _snapshot_gate(
            live_embedding,
            snap_embedding,
            snap_engine,
            stored_engine,
            snap_independent,
        )
        if snapshot_score is not None:
            print(
                f"[FACE] Snapshot gate: {snapshot_score:.1f}% "
                f"(need {min(SNAPSHOT_GATE_THRESHOLD, FACE_THRESHOLD):g}%)"
            )

    authenticated = gate1 and gate2
    if authenticated:
        _remember_verified(live_embedding)

    print(
        f"[FACE] Verification score: {score:.1f}% (required {FACE_THRESHOLD}%) "
        f"| Authenticated: {authenticated}"
    )
    return _verification_result(
        authenticated, score, live_embedding, return_embedding
    )


def _compare_webcam(
    stored_embeddings,
    stored_engine,
    snap_embedding,
    snap_engine,
    snap_independent,
    frames_to_check,
    check_snapshot,
    return_embedding,
):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        cap.release()
        print("[FACE] Could not open the server webcam for verification.")
        return _verification_result(False, 0.0, None, return_embedding)

    print("[FACE] Opening live webcam for face verification (Face Authentication)...")

    scores: List[float] = []
    frames_passed = 0
    frames_with_face = 0
    live_embedding = None
    best_live_score = 0.0
    frame_history: List[np.ndarray] = []
    last_bbox = last_score = last_color = None

    try:
        for frame_index in range(frames_to_check):
            ok, frame = cap.read()
            if not ok:
                break

            frame_history.append(frame.copy())

            if frame_index % 3 == 0:
                analysis = _analyze_face(
                    frame, strict_quality=False, engine=stored_engine
                )
                if analysis is not None and analysis[2] == stored_engine:
                    embedding, bbox, _ = analysis
                    score = _calibrate_face_score(
                        best_similarity([embedding], stored_embeddings)
                    )
                    scores.append(score)
                    frames_with_face += 1
                    if score >= FACE_THRESHOLD:
                        frames_passed += 1
                        if score > best_live_score:
                            best_live_score = score
                            live_embedding = embedding.copy()
                    last_color = (
                        (0, 255, 0) if score >= FACE_THRESHOLD else (0, 0, 255)
                    )
                    last_bbox, last_score = bbox, score
                else:
                    last_bbox = last_score = last_color = None

            _draw_face_overlay(frame, last_bbox, last_score, last_color)
            cv2.imshow("Face Authentication", frame)
            if (cv2.waitKey(30) & 0xFF) == ord("q"):
                print("[FACE] Authentication cancelled by user.")
                break

            if frames_with_face >= 6 and _early_webcam_success(
                scores,
                frames_passed,
                frames_with_face,
                live_embedding,
                snap_embedding,
                snap_engine,
                snap_independent,
                stored_engine,
                check_snapshot,
                frame_history,
            ):
                print("[FACE] Early authentication success: all gates cleared.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)

    if not scores:
        print("[FACE] No face detected during authentication.")
        return _verification_result(False, 0.0, None, return_embedding)

    median_score = float(np.median(scores))
    consistency = (frames_passed / frames_with_face * 100) if frames_with_face else 0
    print(f"[FACE] Median score  : {median_score:.1f}%")
    print(f"[FACE] Consistency   : {consistency:.0f}% of frames passed threshold")

    if frames_with_face < 3:
        print("[FACE] Not enough usable face frames; authentication denied.")
        return _verification_result(
            False, median_score, live_embedding, return_embedding
        )

    is_live, variance = _check_liveness(frame_history, num_frames=10)
    if not is_live:
        print(
            f"[FACE] Liveness check failed (variance {variance:.2f}); "
            "authentication denied."
        )
        return _verification_result(
            False, median_score, live_embedding, return_embedding
        )

    if (
        median_score < FACE_THRESHOLD
        or consistency < FACE_WEBCAM_MIN_CONSISTENCY
    ):
        print("[FACE] Gate 1 FAILED - person does not match registered voter.")
        return _verification_result(
            False, median_score, live_embedding, return_embedding
        )

    if check_snapshot and snap_embedding is not None and live_embedding is not None:
        passed, snapshot_score = _snapshot_gate(
            live_embedding,
            snap_embedding,
            snap_engine,
            stored_engine,
            snap_independent,
        )
        if snapshot_score is not None:
            print(
                f"[FACE] Snapshot gate : {snapshot_score:.1f}% "
                f"(need {min(SNAPSHOT_GATE_THRESHOLD, FACE_THRESHOLD):g}%)"
            )
        if not passed:
            print("[FACE] Gate 2 FAILED - possible impersonation attempt.")
            return _verification_result(
                False, median_score, live_embedding, return_embedding
            )

    _remember_verified(live_embedding)
    print("[FACE] Authentication PASSED - both gates cleared.")
    return _verification_result(
        True, median_score, live_embedding, return_embedding
    )


def _draw_face_overlay(frame, bbox, score, color) -> None:
    if bbox is not None and color is not None and score is not None:
        x1, y1, x2, y2 = bbox.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"Score: {score:.0f}% (need {FACE_THRESHOLD}%)",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    else:
        cv2.putText(
            frame,
            "Keep face in frame",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 165, 255),
            2,
        )


def _early_webcam_success(
    scores,
    frames_passed,
    frames_with_face,
    live_embedding,
    snap_embedding,
    snap_engine,
    snap_independent,
    stored_engine,
    check_snapshot,
    frame_history,
) -> bool:
    if frames_with_face < 6:
        return False

    consistency = frames_passed / frames_with_face * 100
    if (
        float(np.median(scores)) < FACE_THRESHOLD
        or consistency < FACE_WEBCAM_MIN_CONSISTENCY
    ):
        return False

    if check_snapshot and snap_embedding is not None and live_embedding is not None:
        passed, _ = _snapshot_gate(
            live_embedding,
            snap_embedding,
            snap_engine,
            stored_engine,
            snap_independent,
        )
        if not passed:
            return False

    is_live, _ = _check_liveness(frame_history, num_frames=10)
    return is_live


# ─────────────────────────────────────────────────────────────
# Duplicate / impersonation checks
# ─────────────────────────────────────────────────────────────


def _same_aadhaar(left, right) -> bool:
    normalized_left = normalize_aadhaar(left)
    normalized_right = normalize_aadhaar(right)
    return bool(normalized_left and normalized_right and normalized_left == normalized_right)


def _embedding_from_frame(frame, engine: Optional[str] = None):
    if frame is None:
        return [], None
    analysis = _analyze_face(frame, strict_quality=False, engine=engine)
    if analysis is None:
        return [], None
    embedding, _, frame_engine = analysis
    return [embedding], frame_engine


def _frames_from_input(face_input) -> List[np.ndarray]:
    if isinstance(face_input, (list, tuple)):
        items = list(face_input)
    else:
        items = [face_input]
    frames = []
    for item in items:
        frame = _load_face_frame(item)
        if frame is not None:
            frames.append(frame)
    return frames


def _extract_embedding_candidates(face_input) -> Dict[str, List[np.ndarray]]:
    """Returns probe embeddings grouped by feature-space engine.

    Image input produces both an ArcFace and a legacy Haar probe when possible.
    This lets duplicate detection still cover voters enrolled with the old
    fallback, while cross-engine comparisons remain impossible.
    """
    if face_input is None:
        return {}

    if isinstance(face_input, dict):
        embeddings = _validate_embeddings(face_input.get("embeddings"))
        engine = face_input.get("engine") or _infer_engine(embeddings)
        return {engine: embeddings} if embeddings and engine else {}

    if isinstance(face_input, np.ndarray):
        if face_input.ndim == 1:
            embeddings = _validate_embeddings([face_input])
            engine = _infer_engine(embeddings)
            return {engine: embeddings} if engine else {}
        if face_input.ndim == 2 and face_input.shape[1] in (
            ARCFACE_EMBEDDING_SIZE,
            HAAR_EMBEDDING_SIZE,
        ):
            embeddings = _validate_embeddings(face_input)
            engine = _infer_engine(embeddings)
            return {engine: embeddings} if engine else {}
        frames = [face_input]
    elif isinstance(face_input, (list, tuple)):
        if face_input and all(
            isinstance(item, np.ndarray) and item.ndim == 1 for item in face_input
        ):
            embeddings = _validate_embeddings(face_input)
            engine = _infer_engine(embeddings)
            return {engine: embeddings} if engine else {}
        if face_input and all(
            isinstance(item, np.ndarray) and item.ndim == 2 for item in face_input
        ):
            embeddings = _validate_embeddings(
                [row for item in face_input for row in item]
            )
            engine = _infer_engine(embeddings)
            return {engine: embeddings} if engine else {}
        frames = _frames_from_input(face_input)
    elif isinstance(face_input, (bytes, bytearray, memoryview)):
        raw = bytes(face_input)
        if not raw:
            return {}
        # Only attempt to unpickle application-produced templates, not images.
        if not raw.startswith(_IMAGE_MAGIC):
            embeddings, engine, _ = _unpack_template(raw)
            if embeddings and engine:
                return {engine: embeddings}
        frames = _frames_from_input(raw)
    else:
        frames = _frames_from_input(face_input)

    candidates: Dict[str, List[np.ndarray]] = {}
    for frame in frames:
        for engine in (ENGINE_ARCFACE, ENGINE_HAAR):
            embeddings, detected_engine = _embedding_from_frame(frame, engine)
            if embeddings and detected_engine:
                candidates.setdefault(detected_engine, []).extend(embeddings)
    return candidates


def _extract_embedding_from_input(face_input) -> Tuple[List[np.ndarray], Optional[str]]:
    """Backwards-compatible single-engine view of ``_extract_embedding_candidates``."""
    candidates = _extract_embedding_candidates(face_input)
    if ENGINE_ARCFACE in candidates:
        return candidates[ENGINE_ARCFACE], ENGINE_ARCFACE
    for engine, embeddings in candidates.items():
        return embeddings, engine
    return [], None


def _best_face_match(
    probe_embeddings: Any,
    probe_engine: Optional[str] = None,
    voters: Sequence[Dict[str, Any]] = (),
    threshold: float = 0.0,
    exclude_aadhaar: Optional[str] = None,
    claimed_aadhaar: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Returns info for the best-matching voter at or above ``threshold``.

    ``probe_embeddings`` may be a single-engine list/array (with
    ``probe_engine``) or a ``{engine: embeddings}`` mapping produced by
    ``_extract_embedding_candidates``.
    """
    if isinstance(probe_embeddings, dict):
        probe_sets: Dict[str, List[np.ndarray]] = {}
        for engine, values in probe_embeddings.items():
            validated = _validate_embeddings(values)
            if validated and engine:
                probe_sets[engine] = validated
    else:
        probes = _validate_embeddings(probe_embeddings)
        if not probes:
            return None
        engine = probe_engine or _infer_engine(probes)
        probe_sets = {engine: probes} if engine else {}

    if not probe_sets:
        return None

    best_voter = None
    best_score = 0.0

    for voter in voters:
        if not voter.get("face_encoding"):
            continue
        if exclude_aadhaar and _same_aadhaar(
            voter.get("aadhaar_number", ""), exclude_aadhaar
        ):
            continue

        stored, stored_engine, _ = _unpack_template(voter["face_encoding"])
        probes = probe_sets.get(stored_engine)
        if not stored or probes is None:
            # Never compare ArcFace vectors with Haar pixel vectors.
            continue

        score = _calibrate_face_score(best_similarity(probes, stored))
        if score > best_score:
            best_score = score
            best_voter = voter

    if best_voter is None or best_score < threshold:
        return None

    return {
        "voter_id": best_voter.get("voter_id"),
        "name": best_voter.get("name", ""),
        "aadhaar_number": mask_aadhaar(best_voter.get("aadhaar_number")),
        "score": round(best_score, 1),
        "has_voted": bool(best_voter.get("has_voted")),
        "matches_claimed": _same_aadhaar(
            best_voter.get("aadhaar_number"), claimed_aadhaar
        ),
    }


def check_duplicate_face(
    new_face_bytes,
    threshold: Optional[float] = None,
    image_input=None,
):
    """Checks whether a face is already registered under another voter.

    Passing ``image_input`` as well as the template lets duplicate detection
    probe both ArcFace and legacy Haar feature spaces for the same capture.
    """
    if new_face_bytes is None and image_input is None:
        return False, None

    threshold = FACE_DUPLICATE_THRESHOLD if threshold is None else threshold
    candidates = _extract_embedding_candidates(
        image_input if image_input is not None else new_face_bytes
    )
    if not candidates:
        print("[FACE] Duplicate check could not read the supplied face template.")
        return False, None

    from database.db import get_all_voters_face_encodings

    match = _best_face_match(
        candidates,
        voters=get_all_voters_face_encodings(),
        threshold=threshold,
    )
    if match:
        print(
            f"[FACE] Duplicate face detected: matches registered voter "
            f"{match['name']} (Aadhaar: {match['aadhaar_number']}) "
            f"with score {match['score']:.1f}%"
        )
        return True, match
    return False, None


def best_face_match(
    face_input,
    threshold: float = 0.0,
    exclude_aadhaar: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Returns the closest enrolled face regardless of the duplicate gate.

    Used by the live capture cards so a voter sees a similarity percentage the
    moment the snapshot is taken. ``threshold=0.0`` still requires a non-zero
    similarity, so an empty database or unusable frame returns ``None``.
    """
    candidates = _extract_embedding_candidates(face_input)
    if not candidates:
        return None

    from database.db import get_all_voters_face_encodings

    return _best_face_match(
        candidates,
        voters=get_all_voters_face_encodings(),
        threshold=threshold,
        exclude_aadhaar=exclude_aadhaar,
    )


def check_duplicate_face_vote(
    face_input,
    threshold: Optional[float] = None,
    claimed_aadhaar: Optional[str] = None,
):
    """Checks whether a live face belongs to a voter who has already voted."""
    if face_input is None:
        return False, None

    threshold = FACE_DUPLICATE_THRESHOLD if threshold is None else threshold
    candidates = _extract_embedding_candidates(face_input)
    if not candidates:
        return False, None

    from database.db import get_voted_voters_face_encodings

    match = _best_face_match(
        candidates,
        voters=get_voted_voters_face_encodings(),
        threshold=threshold,
        claimed_aadhaar=claimed_aadhaar,
    )
    if match:
        print(
            f"[FACE SECURITY ALERT] Duplicate vote attempt blocked! Live face matches "
            f"voter '{match['name']}' ({match['aadhaar_number']}) who has ALREADY voted. "
            f"Match score: {match['score']:.1f}%"
        )
        return True, match
    return False, None


def detect_face_owner(
    face_input, claimed_aadhaar: Optional[str] = None, threshold: Optional[float] = None
):
    """Detects whether a face belongs to a different registered voter."""
    if face_input is None:
        return False, None

    threshold = FACE_DUPLICATE_THRESHOLD if threshold is None else threshold
    candidates = _extract_embedding_candidates(face_input)
    if not candidates:
        return False, None

    from database.db import get_all_voters_face_encodings

    match = _best_face_match(
        candidates,
        voters=get_all_voters_face_encodings(),
        threshold=threshold,
        exclude_aadhaar=claimed_aadhaar,
        claimed_aadhaar=claimed_aadhaar,
    )
    if match:
        print(
            f"[FACE SECURITY ALERT] Impersonation detected! Live face belongs to "
            f"'{match['name']}' ({match['aadhaar_number']}), not claimed Aadhaar "
            f"{mask_aadhaar(claimed_aadhaar)}. Match score: {match['score']:.1f}%"
        )
        return True, match
    return False, None
