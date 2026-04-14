# RIE
# Reality Integrity Engine (RIE)
**Confidence-Driven Multi-Sensor Edge AI System**

---

## Overview

Most AI systems trust their inputs blindly. RIE does the opposite.

Before acting, RIE asks: *"Can I trust what I'm sensing right now?"* It scores the integrity of its own perception, then decides how much intelligence to apply — acting autonomously when confident, escalating to an LLM for diagnosis when uncertain, and entering safe mode when perception breaks down entirely.

This is not object detection. This is not sensor fusion. This is a system that knows when it might be wrong.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     SENSOR STREAM                           │
│         (simulated CSV or real hardware feed)               │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  PERCEPTION LAYER                           │
│  - Ingest multi-sensor readings (temp, vibration, prox)     │
│  - Compute temporal delta (current vs previous reading)     │
│  - Detect cross-sensor disagreement                         │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              INTEGRITY CLASSIFIER (Model 1)                 │
│  - Random Forest trained on labelled sensor scenarios       │
│  - Input: [temp, vibration, proximity, temp_delta, ...]     │
│  - Output: integrity label (HIGH / MEDIUM / LOW)            │
│            + confidence score (0.0 → 1.0)                  │
│  - Runs continuously, every cycle, fully offline            │
└─────────────────────┬───────────────────────────────────────┘
                      │
          ┌───────────┼───────────┐
          │           │           │
          ▼           ▼           ▼
       HIGH         MEDIUM       LOW
          │           │           │
          ▼           ▼           ▼
   Autonomous    LLM invoked   Safe mode
     action      for diagnosis   + LLM
                      │           │
                      └─────┬─────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  LLM AGENT (Model 2)                        │
│  - Local Ollama instance (llama3.2), no cloud               │
│  - Input: sensor context + integrity label + confidence     │
│  - Output: plain-English anomaly explanation                │
│            + recommended operator action                    │
│  - Invoked only on MEDIUM / LOW — not every cycle           │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    ACTION LAYER                             │
│  HIGH   → Log + continue autonomously                       │
│  MEDIUM → Print warning + LLM explanation to operator       │
│  LOW    → Halt + print critical alert + LLM diagnosis       │
└─────────────────────────────────────────────────────────────┘
```

---

## Pipeline — Step by Step

### Step 1: Data Generation (`src/generate_data.py`)
Simulates labelled sensor readings across three integrity scenarios:
- **HIGH** — sensors stable, consistent, temporally predictable
- **MEDIUM** — sensors noisy, partially disagreeing
- **LOW** — sensors chaotic, impossible deltas, cross-sensor conflict

Output: `data/generated_data.csv`

This file is a stand-in. In production, replace with a real sensor feed adapter.

---

### Step 2: Classifier Training (`src/train_classifier.py`)
Trains a Random Forest classifier on the generated data.

Features used:
- `temp` — raw temperature reading
- `vibration` — raw vibration amplitude
- `proximity` — raw proximity distance
- `temp_delta` — change from previous temperature reading
- `vibration_delta` — change from previous vibration reading
- `proximity_delta` — change from previous proximity reading

Output: `models/integrity_classifier.pkl`

Run once. Re-run only if training data changes.

---

### Step 3: Integrity Scoring (`src/classifier.py`)
Loads the saved model and exposes a single function:

```python
get_integrity(sensor_data: dict) -> (label: str, confidence: float)
```

Returns a label (`high`, `medium`, `low`) and a confidence score. Called on every cycle of the pipeline.

---

### Step 4: LLM Anomaly Diagnosis (`src/llm_agent.py`)
Connects to a local Ollama instance and exposes:

```python
explain_anomaly(sensor_data: dict, label: str, confidence: float) -> str
```

Constructs a structured prompt from sensor context, sends to `llama3.2`, returns a plain-English explanation of what is wrong and what the operator should check.

Only called when integrity is `medium` or `low`.

---

### Step 5: Orchestration (`src/pipeline.py`)
Ties everything together. Reads the sensor stream row by row (simulating real-time), calls the classifier each cycle, routes to the LLM when needed, and prints structured output to the CLI.

---

## Two-Model Design Rationale

| | Integrity Classifier | LLM Agent |
|---|---|---|
| **Type** | Random Forest (sklearn) | Large Language Model (Ollama) |
| **Job** | Score perception reliability | Explain anomalies in natural language |
| **Runs** | Every cycle | Only on anomalies (~20% of cycles) |
| **Latency** | Milliseconds | Seconds |
| **Trained on** | Labelled sensor scenarios | Pretrained + prompt-engineered |
| **Cloud needed** | No | No |

The classifier handles speed and consistency. The LLM handles reasoning and communication. They do not overlap.

---

## Key Design Principles

**1. Perception validation before action**
The system verifies the reliability of its inputs before trusting them. Integrity scoring is a prerequisite to acting, not an afterthought.

**2. Compute proportional to uncertainty**
The LLM — the most expensive component — runs only when the classifier flags a problem. Under normal conditions, the system operates on the classifier alone.

**3. Graceful degradation**
LOW integrity does not cause a crash or silent failure. It triggers a defined safe mode: halt, explain, escalate. The system fails loudly and informatively.

**4. Human-in-the-loop by design**
MEDIUM integrity is not an autonomous decision boundary. It is an explicit escalation to a human operator, with a machine-generated explanation to make that escalation actionable.

**5. Swappable data layer**
`generate_data.py` is a placeholder. The rest of the pipeline is agnostic to data source — swap in a serial port reader, MQTT subscriber, or REST poller without touching classifier or LLM logic.

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Pull the LLM (requires Ollama installed)
ollama pull llama3.2

# Generate training data
python src/generate_data.py

# Train the classifier
python src/train_classifier.py

# Run the pipeline
python src/pipeline.py
```

---

## Project Structure

```
reality-integrity-engine/
│
├── README.md                       # this file
├── requirements.txt
│
├── data/
│   └── generated_data.csv          # generated sensor data (gitignored)
│
├── src/
│   ├── generate_data.py            # sensor data simulator
│   ├── train_classifier.py         # model training script
│   ├── classifier.py               # integrity scoring interface
│   ├── llm_agent.py                # Ollama prompt + response logic
│   └── pipeline.py                 # main orchestration loop
│
└── models/
    └── integrity_classifier.pkl    # saved model (gitignored)
```


**Functional Test Cases**

| # | Test | Input | Expected Output |
|---|------|-------|-----------------|
| F1 | HIGH integrity — autonomous action | Stable readings, small deltas | Label: `high`, green CLI output, no LLM call |
| F2 | MEDIUM integrity — LLM invoked | Noisy readings, moderate deltas | Label: `medium`, yellow output, LLM explanation printed |
| F3 | LOW integrity — safe mode | Chaotic readings, impossible deltas | Label: `low`, red output, safe mode triggered, LLM diagnosis printed |
| F4 | Classifier loads correctly | `integrity_classifier.pkl` exists | No error, model loads on first call |
| F5 | Classifier fails gracefully | `integrity_classifier.pkl` missing | Clear `FileNotFoundError` with instructions |
| F6 | Confidence score returned | Any valid input | Float between 0.0 and 1.0 |
| F7 | LLM response is bounded | MEDIUM/LOW input | Response is 3 sentences or fewer |
| F8 | Data generator output schema | Run `generate_data.py` | CSV with exactly 7 columns including `label` |
| F9 | Pipeline reads full dataset | 2000 row CSV | All 2000 cycles processed, summary printed |
| F10 | LLM not called on HIGH | 100 HIGH integrity rows | 0 LLM invocations in summary |

---

**Non-Functional Test Cases**

| # | Test | What to measure | Acceptable threshold |
|---|------|-----------------|----------------------|
| N1 | Classifier inference speed | Time per `get_integrity()` call | < 10ms |
| N2 | LLM response time | Time from call to response | < 10s on CPU |
| N3 | LLM invocation rate | % of cycles that trigger LLM | ~20% on balanced data |
| N4 | Memory usage | RAM during full pipeline run | < 500MB |
| N5 | Offline operation | Run with no internet, no cloud | Pipeline completes without network calls |
| N6 | Classifier accuracy | Test split evaluation | ≥ 95% |
| N7 | Pipeline stability | Run 2000 cycles uninterrupted | No crashes, no silent failures |
| N8 | Feature mismatch handling | Wrong column names in input | Raises clear error, doesn't silently misclassify |

---


## Hackathon Track
**Track 2: Automation** — Edge AI without cloud dependency, targeting predictive maintenance and smart monitoring use cases.
