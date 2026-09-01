# Message Notification Router

An AI-powered WhatsApp message routing system that triages incoming multimodal messages (text, image, voice) into `notify`, `digest`, or `mute` actions.

## Architecture

The system uses a **bounded agentic tool-calling loop** with deterministic safety gates:

```
code/
├── main.py                    # Entry point
├── requirements.txt           # Dependencies
├── .env.example               # API key template
├── core/
│   ├── __init__.py
│   ├── data_loader.py         # Loads & indexes all 13 CSV context files
│   ├── agent.py               # Agentic tool-calling loop (max 4 iterations)
│   ├── provider.py            # LLM/VLM provider (GPT-4o + Whisper)
│   ├── tools.py               # Tool schemas for the agent
│   ├── schema.py              # 3-tier output schema matcher
│   ├── safety_gate.py         # Deterministic safety overrides
│   └── pipeline.py            # Orchestrator with graceful fallback
└── evaluation/
    ├── __init__.py
    └── main.py                # Granular evaluation (accuracy, Jaccard, calibration)
```

## Quick Start

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your API key
cp .env.example .env
# Open .env and replace sk-your-key-here with your actual OpenAI API key

# 4. Run on sample data (for development)
python3 main.py --input ../dataset/sample_messages.csv --output ../dataset/output.csv

# 5. Run on full test data
python3 main.py --input ../dataset/messages.csv --output ../dataset/output.csv

# 6. Evaluate against ground truth
python3 evaluation/main.py --predictions ../dataset/output.csv --ground-truth ../dataset/sample_messages.csv
```

## How It Works

1. **Data Loading**: All 13 context CSVs (users, groups, businesses, history, events, media, notifications) are loaded into indexed in-memory structures.

2. **Agent Loop**: For each message, the agent receives the full contextual profile (user engagement stats, group membership, business relationship, notification fatigue) and can use tools:
   - `inspect_image`: Sends the image to GPT-4o Vision for analysis.
   - `transcribe_audio`: Sends audio to Whisper for transcription.
   - `query_history`: Retrieves past messages and user reactions.
   - `submit_decision`: Commits the final routing action.

3. **Safety Gates**: After the LLM decides, deterministic Python code enforces:
   - Scam/spam → hard mute
   - Business opt-out → mute promotions
   - Muted groups → downgrade to digest (unless urgent)
   - DND window → downgrade to digest (unless urgent)

4. **Schema Matching**: A 3-tier matcher (exact → normalized → token-subset) ensures LLM verbosity doesn't break the output schema.

5. **Pipeline Fallback**: If the entire agent crashes, the orchestrator emits a safe `digest` row so no message is ever dropped.

## Mock Mode

If no `OPENAI_API_KEY` is set, the system runs in **mock mode** with a smart heuristic-based router that analyzes message keywords to produce reasonable predictions. This allows local testing without API costs.
