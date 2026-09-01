from typing import Dict, Any, List

TOOL_SCHEMAS = [
    {
        "name": "transcribe_audio",
        "description": "Transcribe an audio voice note to text.",
        "input_schema": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "The media_id of the voice note."}
            },
            "required": ["media_id"]
        }
    },
    {
        "name": "inspect_image",
        "description": "Examine an image poster or screenshot. This tool dynamically fetches the image pixels for analysis.",
        "input_schema": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "The media_id of the image."},
                "focus_question": {"type": "string", "description": "Specific question about what to look for in the image."}
            },
            "required": ["media_id", "focus_question"]
        }
    },
    {
        "name": "query_history",
        "description": "Query the user's historical interactions with a specific sender or group to find evidence.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query_target_id": {"type": "string", "description": "The group_id or sender_user_id to look up."}
            },
            "required": ["query_target_id"]
        }
    },
    {
        "name": "submit_decision",
        "description": "Submit the final routing decision.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "One of: notify, digest, mute"},
                "message_type": {"type": "string", "description": "One of: personal, urgent, event, payment, business_update, promotion, greeting, forward, spam, scam, unknown"},
                "reason": {"type": "string", "description": "Short human-readable explanation."},
                "confidence": {"type": "number", "description": "Float between 0 and 1."},
                "evidence_message_ids": {"type": "string", "description": "Semicolon-separated historical message IDs, or 'none'."}
            },
            "required": ["action", "message_type", "reason", "confidence", "evidence_message_ids"]
        }
    }
]
