from typing import Dict, Any
from core.data_loader import DatasetRepository, MessageRow
from core.agent import Agent
from core.schema import SchemaMatcher
from core.safety_gate import SafetyGate

class PipelineOrchestrator:
    def __init__(self, repo: DatasetRepository, agent: Agent, schema_matcher: SchemaMatcher, safety_gate: SafetyGate):
        self.repo = repo
        self.agent = agent
        self.schema_matcher = schema_matcher
        self.safety_gate = safety_gate

    def process(self, msg: MessageRow) -> Dict[str, Any]:
        """
        Orchestrates the processing of a single message.
        Guarantees a valid output dictionary is returned, even if the agent fails completely.
        """
        result = {
            "message_id": msg.message_id,
            "action": "digest",
            "message_type": "unknown",
            "reason": "",
            "confidence": 0.0,
            "evidence_message_ids": "none"
        }

        try:
            decision_args, _ = self.agent.run(msg)
            if not decision_args:
                result["reason"] = "Agent loop exhausted without decision. Fallback to digest."
                return result
                
            # Parse from agent
            raw_action = decision_args.get("action", "")
            raw_message_type = decision_args.get("message_type", "")
            raw_reason = decision_args.get("reason", "")
            
            try:
                conf = float(decision_args.get("confidence", 0.5))
            except (ValueError, TypeError):
                conf = 0.5
                
            evidence = decision_args.get("evidence_message_ids", "none")
            
            # Apply schema matcher
            clean_action = self.schema_matcher.match_action(raw_action)
            clean_message_type = self.schema_matcher.match_message_type(raw_message_type)
            
            # Apply safety gates (Deterministic Overrides)
            safe_action, safe_type, safe_reason = self.safety_gate.evaluate(msg, clean_action, clean_message_type, raw_reason)
            
            result["action"] = safe_action
            result["message_type"] = safe_type
            result["reason"] = safe_reason
            result["confidence"] = conf
            result["evidence_message_ids"] = evidence
            
        except Exception as e:
            result["reason"] = f"Catastrophic failure in pipeline: {str(e)}. Fallback to digest."
            result["action"] = "digest"
            result["message_type"] = "unknown"
            
        return result
