import csv
import sys
from pathlib import Path
import os

# Add code directory to path so we can import core
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    # If dotenv not installed, try manual loading
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ[key.strip()] = val.strip()

from core.data_loader import DatasetRepository
from core.provider import LLMProvider
from core.agent import Agent
from core.schema import SchemaMatcher
from core.safety_gate import SafetyGate
from core.pipeline import PipelineOrchestrator

def main(messages_file: str, output_file: str):
    dataset_dir = Path(messages_file).parent
    print(f"Loading dataset from {dataset_dir}...")
    repo = DatasetRepository(str(dataset_dir))
    
    provider = LLMProvider()
    agent = Agent(repo, provider)
    schema = SchemaMatcher()
    safety = SafetyGate(repo)
    pipeline = PipelineOrchestrator(repo, agent, schema, safety)
    
    messages = repo.load_messages(messages_file)
    print(f"Loaded {len(messages)} messages to process.")
    
    results = []
    
    for i, msg in enumerate(messages):
        print(f"Processing message {i+1}/{len(messages)}: {msg.message_id}")
        result = pipeline.process(msg)
        results.append(result)
        
    print(f"Writing results to {output_file}...")
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"])
        writer.writeheader()
        for res in results:
            writer.writerow(res)
            
    print("Done!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="../dataset/messages.csv")
    parser.add_argument("--output", type=str, default="../dataset/output.csv")
    args = parser.parse_args()
    
    input_path = Path(__file__).parent / args.input
    output_path = Path(__file__).parent / args.output
    
    main(str(input_path.resolve()), str(output_path.resolve()))
