import os
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'integrity_classifier.pkl')
FEATURES = ['temp', 'vibration', 'proximity', 'temp_delta', 'vibration_delta', 'proximity_delta']

_model = None


def _load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run train_classifier.py first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def get_integrity(sensor_data: dict) -> tuple[str, float]:
    """
    Score the integrity of a sensor reading.

    Args:   
        sensor_data: dict with keys matching FEATURES
        e.g. {'temp': 25.1, 'vibration': 0.51, 'proximity': 99.8, 'temp_delta': 0.1, 'vibration_delta': 0.01, 'proximity_delta': 0.5}

    Returns:
        label      : 'high', 'medium', or 'low'
        confidence : float 0.0 → 1.0 (max class probability)
    """
    clf = _load_model()

    features = pd.DataFrame([sensor_data])[FEATURES]
    label = clf.predict(features)[0]
    confidence = float(np.max(clf.predict_proba(features)))

    return label, confidence