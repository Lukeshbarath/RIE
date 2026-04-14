
import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42
N_SAMPLES = 2000
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'generated_data.csv')


def generate_readings(scenario: str) -> dict:
    

    if scenario == 'high':
        temp = np.random.normal(25, 1)
        vibration = np.random.normal(0.5, 0.05)
        proximity = np.random.normal(100, 2)
        temp_delta = np.random.normal(0, 0.3)
        vibration_delta = np.random.normal(0, 0.02)
        proximity_delta = np.random.normal(0, 1)

    elif scenario == 'medium':
        temp = np.random.normal(25, 4)
        vibration = np.random.normal(0.5, 0.2)
        proximity = np.random.normal(100, 10)
        temp_delta = np.random.normal(0, 2)
        vibration_delta = np.random.normal(0, 0.1)
        proximity_delta = np.random.normal(0, 8)

    else:  # low
        temp = np.random.normal(25, 12)
        vibration = np.random.normal(0.5, 0.8)
        proximity = np.random.normal(100, 40)
        temp_delta = np.random.normal(0, 15)       # impossible jumps
        vibration_delta = np.random.normal(0, 0.6)
        proximity_delta = np.random.normal(0, 35)  # impossible jumps

    return {
        'temp': round(temp, 3),
        'vibration': round(vibration, 4),
        'proximity': round(proximity, 2),
        'temp_delta': round(temp_delta, 3),
        'vibration_delta': round(vibration_delta, 4),
        'proximity_delta': round(proximity_delta, 2),
        'label': scenario
    }


def generate_dataset(n: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    np.random.seed(seed)
    scenarios = np.random.choice(
        ['high', 'medium', 'low'],
        size=n,
        p=[0.5, 0.3, 0.2]  # normal readings
    )
    rows = [generate_readings(s) for s in scenarios]
    return pd.DataFrame(rows)


if __name__ == '__main__':
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df = generate_dataset()
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Generated {len(df)} samples → {OUTPUT_PATH}")
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")
    print(f"\nSample rows:\n{df.head(3)}")