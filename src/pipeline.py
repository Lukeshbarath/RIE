import os
import sys
import time
import argparse
import pandas as pd

# Allow imports from src/
sys.path.insert(0, os.path.dirname(__file__))

from classifier import get_integrity
from llm_agent import explain_anomaly

# ── ANSI colours for CLI output ──────────────────────────────────────────────
GREEN  = '\033[92m'
YELLOW = '\033[93m'
RED    = '\033[91m'
RESET  = '\033[0m'
BOLD   = '\033[1m'

DEFAULT_DATA = os.path.join(os.path.dirname(__file__), '..', 'data', 'generated_data.csv')
DEFAULT_DELAY = 0.3  # seconds between cycles (set to 0 for max speed)


def format_reading(sensor_data: dict) -> str:
    return (
        f"temp={sensor_data['temp']:.2f}°C "
        f"vib={sensor_data['vibration']:.4f}g "
        f"prox={sensor_data['proximity']:.1f}cm"
    )


def run_pipeline(data_path: str, delay: float):
    print(f"\n{BOLD}=== Reality Integrity Engine ==={RESET}")
    print(f"Data source : {data_path}")
    print(f"Cycle delay : {delay}s\n")

    if not os.path.exists(data_path):
        print(f"{RED}ERROR: Data file not found at {data_path}{RESET}")
        print("Run: python src/generate_data.py")
        sys.exit(1)

    df = pd.read_csv(data_path)
    total = len(df)
    llm_calls = 0

    for i, row in df.iterrows():
        sensor_data = {
            'temp':              row['temp'],
            'vibration':         row['vibration'],
            'proximity':         row['proximity'],
            'temp_delta':        row['temp_delta'],
            'vibration_delta':   row['vibration_delta'],
            'proximity_delta':   row['proximity_delta'],
        }

        label, confidence = get_integrity(sensor_data)
        reading_str = format_reading(sensor_data)
        cycle_num = f"[{i+1:04d}/{total}]"

        # ── HIGH integrity ───────────────────────────────────────────────────
        if label == 'high':
            print(f"{GREEN}{cycle_num} HIGH ({confidence:.0%}) | {reading_str} | ✓ Acting autonomously{RESET}")

        # ── MEDIUM integrity ─────────────────────────────────────────────────
        elif label == 'medium':
            print(f"\n{YELLOW}{cycle_num} MEDIUM ({confidence:.0%}) | {reading_str}{RESET}")
            print(f"{YELLOW}  ⚠ Anomaly detected — invoking LLM for diagnosis...{RESET}")
            explanation = explain_anomaly(sensor_data, label, confidence)
            print(f"{YELLOW}  LLM → {explanation}{RESET}\n")
            llm_calls += 1

        # ── LOW integrity ────────────────────────────────────────────────────
        elif label == 'low':
            print(f"\n{RED}{BOLD}{cycle_num} LOW ({confidence:.0%}) | {reading_str}{RESET}")
            print(f"{RED}  ✖ SAFE MODE — halting autonomous action{RESET}")
            print(f"{RED}  Invoking LLM for critical diagnosis...{RESET}")
            explanation = explain_anomaly(sensor_data, label, confidence)
            print(f"{RED}  LLM → {explanation}{RESET}\n")
            llm_calls += 1

        if delay > 0:
            time.sleep(delay)

    print(f"\n{BOLD}=== Run complete ==={RESET}")
    print(f"Cycles processed : {total}")
    print(f"LLM invocations  : {llm_calls} ({llm_calls/total:.0%} of cycles)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Reality Integrity Engine')
    parser.add_argument('--data',  default=DEFAULT_DATA, help='Path to sensor CSV')
    parser.add_argument('--delay', default=DEFAULT_DELAY, type=float, help='Seconds between cycles')
    args = parser.parse_args()

    run_pipeline(args.data, args.delay)