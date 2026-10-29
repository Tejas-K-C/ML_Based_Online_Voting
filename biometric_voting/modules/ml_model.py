"""Random-forest decision model for tri-modal biometric authentication."""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import MODEL_PATH

FEATURE_NAMES = ("Face Score", "Fingerprint Score", "Voice Score", "Aadhaar Match")
MODEL_FEATURE_COUNT = len(FEATURE_NAMES)

_clf_cache = None


def generate_training_data(
    n_authentic: int = 300, n_imposter: int = 300, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates synthetic tri-modal training data (1 = authentic, 0 = imposter)."""
    rng = np.random.default_rng(seed)

    authentic = np.column_stack(
        [
            rng.uniform(60, 100, n_authentic),
            rng.uniform(60, 100, n_authentic),
            rng.uniform(50, 100, n_authentic),
            np.ones(n_authentic),
        ]
    )
    imposters = np.column_stack(
        [
            rng.uniform(0, 45, n_imposter),
            rng.uniform(0, 45, n_imposter),
            rng.uniform(0, 40, n_imposter),
            np.zeros(n_imposter),
        ]
    )

    features = np.vstack([authentic, imposters])
    labels = np.array([1] * n_authentic + [0] * n_imposter)
    return features, labels


def _load_existing_model():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        model = joblib.load(MODEL_PATH)
    except Exception:
        return None
    if getattr(model, "n_features_in_", None) != MODEL_FEATURE_COUNT:
        return None
    print(f"[ML] Tri-Modal model already exists at {MODEL_PATH}; loading.")
    return model


def train_model(force_retrain: bool = False):
    """Trains and persists the model, returning the classifier."""
    if not force_retrain:
        existing = _load_existing_model()
        if existing is not None:
            return existing

    print("[ML] Training Tri-Modal Random Forest (Face + Fingerprint + Voice)...")
    features, labels = generate_training_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    classifier = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        class_weight="balanced",
    )
    classifier.fit(x_train, y_train)

    predictions = classifier.predict(x_test)
    accuracy = accuracy_score(y_test, predictions) * 100
    print(f"[ML] Tri-Modal Model Accuracy: {accuracy:.2f}%")
    print(
        classification_report(
            y_test, predictions, target_names=["Imposter", "Authentic"]
        )
    )
    print(f"[ML] Confusion Matrix:\n{confusion_matrix(y_test, predictions)}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(classifier, MODEL_PATH)
    print(f"[ML] Model saved -> {MODEL_PATH}")
    return classifier


def _load_model():
    global _clf_cache
    if _clf_cache is None:
        _clf_cache = train_model()
    return _clf_cache


def reset_model_cache() -> None:
    """Forces the next prediction to reload the persisted model."""
    global _clf_cache
    _clf_cache = None


def predict_authentication(
    face_score: float,
    fingerprint_score: Optional[float] = None,
    voice_score: Optional[float] = None,
    aadhaar_match: bool = True,
    *,
    fp_score: Optional[float] = None,
) -> Tuple[bool, float]:
    """Predicts authenticity using the tri-modal random forest.

    ``fp_score`` is accepted as a keyword alias for backwards compatibility.
    """
    if fingerprint_score is None and fp_score is not None:
        fingerprint_score = fp_score

    classifier = _load_model()
    face_value = float(face_score) if face_score is not None else 0.0
    fingerprint_value = _fallback_score(fingerprint_score, face_value)
    voice_value = _fallback_score(voice_score, face_value)

    features = np.array(
        [[face_value, fingerprint_value, voice_value, int(bool(aadhaar_match))]]
    )
    prediction = bool(classifier.predict(features)[0])
    probability = float(classifier.predict_proba(features)[0][1])
    print(
        f"[ML] Tri-Modal Prediction: {'Authentic' if prediction else 'Imposter'} "
        f"| Probability: {probability:.3f}"
    )
    return prediction, probability


def _fallback_score(value: Optional[float], face_value: float) -> float:
    return float(value) if value is not None else max(face_value, 75.0)


def get_feature_importance() -> Dict[str, float]:
    classifier = _load_model()
    return {
        name: round(float(importance), 4)
        for name, importance in zip(FEATURE_NAMES, classifier.feature_importances_)
    }
