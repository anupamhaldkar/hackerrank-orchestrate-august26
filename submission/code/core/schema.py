import re
from typing import Optional, Set

ALLOWED_ACTIONS = {"notify", "digest", "mute"}
ALLOWED_MESSAGE_TYPES = {
    "personal", "urgent", "event", "payment", "business_update",
    "promotion", "greeting", "forward", "spam", "scam", "unknown"
}

def normalize_string(s: str) -> str:
    """Lowercases and replaces non-alphanumeric chars with underscores."""
    if not s:
        return ""
    s = s.lower().strip()
    s = re.sub(r'[^a-z0-9]+', '_', s)
    return s.strip('_')

def get_tokens(s: str) -> Set[str]:
    if not s:
        return set()
    s = s.lower().strip()
    tokens = set(re.findall(r'[a-z0-9]+', s))
    return tokens

class SchemaMatcher:
    def __init__(self):
        self._types_normalized = {normalize_string(t): t for t in ALLOWED_MESSAGE_TYPES}
        self._types_tokens = {t: get_tokens(t) for t in ALLOWED_MESSAGE_TYPES}

    def match_action(self, raw_action: str) -> str:
        if not raw_action:
            return "digest"  # safe fallback
        norm = normalize_string(raw_action)
        if norm in ALLOWED_ACTIONS:
            return norm
        
        # Token fallback
        tokens = get_tokens(raw_action)
        for act in ALLOWED_ACTIONS:
            if act in tokens:
                return act
        return "digest"

    def match_message_type(self, raw_type: str) -> str:
        if not raw_type:
            return "unknown"
        
        # 1. Exact match
        if raw_type in ALLOWED_MESSAGE_TYPES:
            return raw_type
            
        # 2. Normalized match
        norm = normalize_string(raw_type)
        if norm in self._types_normalized:
            return self._types_normalized[norm]
            
        # 3. Token-subset match
        # If the allowed type's tokens are a strict subset of the raw input's tokens, it's a match.
        # E.g., "business_update" tokens {"business", "update"} inside "this is a business update message"
        raw_tokens = get_tokens(raw_type)
        for allowed_type, allowed_tokens in self._types_tokens.items():
            if allowed_tokens and allowed_tokens.issubset(raw_tokens):
                return allowed_type
                
        # 4. Partial token match (heuristic)
        # e.g., "promotional_offer" -> "promotion"
        # We can just look for the stem.
        for t in ALLOWED_MESSAGE_TYPES:
            if t in norm or t.replace("_", "") in norm:
                return t
        
        return "unknown"
