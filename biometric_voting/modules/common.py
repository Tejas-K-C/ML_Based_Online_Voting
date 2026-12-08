"""Shared helpers for image decoding, vector math, and privacy masking."""

from __future__ import annotations

import base64
import binascii
import io
import os
import pickle
import re
from typing import Any, Sequence

import cv2
import numpy as np

ArrayLike = Any

# Globals a numeric biometric template can legitimately need. Anything else
# (``os.system``, ``builtins.eval``, ``subprocess.Popen``, ...) is rejected so a
# crafted or corrupted template cannot execute code.
_ALLOWED_PICKLE_GLOBALS = {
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


class AllowListedUnpickler(pickle.Unpickler):
    """Unpickler restricted to plain containers and numpy numeric arrays.

    Stored templates must stay loadable, but some paths also unpickle bytes
    supplied by a browser. Whitelisting globals keeps legacy templates working
    while blocking arbitrary object construction.
    """

    def find_class(self, module: str, name: str):
        if (module, name) not in _ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")
        return super().find_class(module, name)


def safe_unpickle(raw: Any, *, label: str = "template") -> Any:
    """Unpickles numeric templates through :class:`AllowListedUnpickler`."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError(f"{label} payload must be bytes, got {type(raw).__name__}")
    return AllowListedUnpickler(io.BytesIO(bytes(raw))).load()


def matches_claimed(voter_aadhaar: Any, claimed_aadhaar: Any) -> bool:
    """True when the matched voter is the claimant (digits-only comparison)."""
    claimed = normalize_aadhaar(claimed_aadhaar)
    if not claimed:
        return False
    return normalize_aadhaar(voter_aadhaar) == claimed


def mask_aadhaar(aadhaar: Any, visible_digits: int = 4) -> str:
    """Returns an Aadhaar number with only the last few digits visible."""
    display = str(aadhaar or "").strip()
    digits = normalize_aadhaar(display)
    if len(digits) <= visible_digits:
        return display or digits
    return f"XXXX-XXXX-{digits[-visible_digits:]}"


def normalize_aadhaar(aadhaar: Any) -> str:
    """Returns only the digits of an Aadhaar value.

    Stored values, user input, and form submissions are not guaranteed to use
    the same formatting (spaces, dashes, integers), so comparisons should always
    go through this helper.
    """
    return re.sub(r"\D", "", str(aadhaar or ""))


def decode_image(image_input: ArrayLike, flags: int = cv2.IMREAD_COLOR):
    """Decodes an image from bytes, a path, a data URL, a file object, or ndarray.

    Returns ``None`` when the input cannot be interpreted as an image.
    """
    if image_input is None:
        return None

    if isinstance(image_input, np.ndarray):
        return image_input

    if isinstance(image_input, (bytes, bytearray, memoryview)):
        raw = bytes(image_input)
        if not raw:
            return None
        return _imdecode(raw, flags)

    if isinstance(image_input, str):
        value = image_input.strip()
        if not value:
            return None
        if value.startswith("data:image"):
            try:
                _, encoded = value.split(",", 1)
                return _imdecode(base64.b64decode(encoded), flags)
            except (ValueError, binascii.Error):
                return None
        if os.path.exists(value):
            return cv2.imread(value, flags)
        return None

    read = getattr(image_input, "read", None)
    if callable(read):
        try:
            raw = read()
        except Exception:  # pragma: no cover - defensive
            return None
        if raw:
            return _imdecode(raw, flags)

    return None


def _imdecode(raw: bytes, flags: int):
    buffer = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(buffer, flags)


def load_color_image(image_input: ArrayLike):
    return decode_image(image_input, cv2.IMREAD_COLOR)


def load_grayscale_image(image_input: ArrayLike):
    return decode_image(image_input, cv2.IMREAD_GRAYSCALE)


def normalize_vector(vector: ArrayLike) -> np.ndarray:
    """Returns an L2-normalised float32 copy of ``vector`` (safe for zero vectors)."""
    array = np.asarray(vector, dtype=np.float32).flatten()
    norm = float(np.linalg.norm(array))
    if norm == 0:
        return array
    return array / norm


def cosine_similarity(a: ArrayLike, b: ArrayLike) -> float:
    """Cosine similarity between two vectors, tolerant of shape mismatches."""
    if a is None or b is None:
        return 0.0

    left = np.asarray(a, dtype=np.float32).flatten()
    right = np.asarray(b, dtype=np.float32).flatten()
    if left.size == 0 or right.size == 0:
        return 0.0

    if left.shape != right.shape:
        left, right = _align_lengths(left, right)

    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def _align_lengths(left: np.ndarray, right: np.ndarray):
    if left.size > right.size:
        left = cv2.resize(left.reshape(-1, 1), (1, right.size)).flatten()
    else:
        right = cv2.resize(right.reshape(-1, 1), (1, left.size)).flatten()
    return left, right


def best_similarity(probe_embeddings: Sequence[ArrayLike],
                    reference_embeddings: Sequence[ArrayLike]) -> float:
    """Highest cosine similarity across two embedding collections."""
    best = 0.0
    for probe in probe_embeddings:
        for reference in reference_embeddings:
            similarity = cosine_similarity(probe, reference)
            if similarity > best:
                best = similarity
    return best


def as_embedding_list(value: Any) -> list:
    """Normalises a pickled ndarray/list of embeddings into a plain list."""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return []
