import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'generated_data.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'integrity_classifier.pkl')

FEATURES = ['temp', 'vibration', 'proximity', 'temp_delta', 'vibration_delta', 'proximity_delta']
LABEL = 'label'


def train():
    # Load data
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Training data not found at {DATA_PATH}. Run generate_data.py first."
        )

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} samples from {DATA_PATH}")

    X = df[FEATURES]
    y = df[LABEL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)


    y_pred = clf.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")

    # Feature importance
    importances = sorted(
        zip(FEATURES, clf.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )
    print("\nFeature importances:")
    for feat, score in importances:
        print(f"  {feat:<20} {score:.4f}")


if __name__ == '__main__':
    train()