import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'generated_data.csv')
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'integrity_classifier.pkl')


# ── Features ──────────────────────────────────────────────────────────
FEATURES = [
    'temp',
    'vibration',
    'proximity',
    'temp_delta',
    'vibration_delta',
    'proximity_delta'
]


def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run generate_data.py first.")
    return pd.read_csv(DATA_PATH)


def train():
    print("\n=== Training Integrity Classifier ===\n")

    df = load_data()

    X = df[FEATURES]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    clf.fit(X_train, y_train)


    y_pred = clf.predict(X_test)

    print("=== Evaluation on Unseen Test Data ===\n")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


    train_acc = clf.score(X_train, y_train)
    test_acc = clf.score(X_test, y_test)

    print(f"\nTrain Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(clf, MODEL_PATH)

    print(f"\nModel saved → {MODEL_PATH}")


if __name__ == '__main__':
    train()