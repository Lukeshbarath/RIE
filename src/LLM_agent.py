import ollama

MODEL = 'llama3.2'

SYSTEM_PROMPT = """You are an edge monitoring agent embedded in an industrial sensor system.
You are called only when the integrity of sensor data has been flagged as unreliable.
Your job is to help a human operator understand what is wrong and what to do next.
Be concise. Never exceed 3 sentences. Do not speculate beyond what the data shows."""


def explain_anomaly(sensor_data: dict, label: str, confidence: float) -> str:
    """
    Generate a plain-English explanation of a sensor anomaly.

    Args:
        sensor_data : dict of current sensor readings + deltas
        label       : 'medium' or 'low'
        confidence  : classifier confidence score

    Returns:
        str: operator-facing explanation and recommended action
    """

    prompt = f"""Sensor integrity check result: {label.upper()} (classifier confidence: {confidence:.0%})

Current Readings:
  Temperature : {sensor_data['temp']:.2f}°C     (delta from last: {sensor_data['temp_delta']:+.2f})
  Vibration   : {sensor_data['vibration']:.4f} g  (delta from last: {sensor_data['vibration_delta']:+.4f})
  Proximity   : {sensor_data['proximity']:.1f} cm  (delta from last: {sensor_data['proximity_delta']:+.1f})

Based on these readings:
1. Which sensor(s) are behaving suspiciously, and why?
2. What is the most likely real-world cause?
3. What should the operator check or do right now?"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': prompt}
        ]
    )

    return response['message']['content'].strip()