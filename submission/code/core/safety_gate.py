from datetime import datetime
from typing import Dict, Any, Tuple
from core.data_loader import DatasetRepository, MessageRow

class SafetyGate:
    def __init__(self, repo: DatasetRepository):
        self.repo = repo

    def evaluate(self, msg: MessageRow, llm_action: str, llm_message_type: str, llm_reason: str) -> Tuple[str, str, str]:
        """
        Takes the LLM's proposed routing decision and applies deterministic overrides.
        Handles both safety downgrades AND notify upgrades.
        Returns the safe (action, message_type, reason).
        """
        action = llm_action
        message_type = llm_message_type
        reason = llm_reason

        # ── PHASE 1: HARD SAFETY OVERRIDES (always run first) ──

        # 1a. Scam → always mute
        if message_type == "scam":
            if action != "mute":
                action = "mute"
                reason = "Safety gate: Forced mute due to scam classification."
            return action, message_type, reason

        # 1b. Spam → always mute
        if message_type == "spam":
            if action != "mute":
                action = "mute"
                reason = "Safety gate: Forced mute due to spam classification."
            return action, message_type, reason

        # ── PHASE 2: BUSINESS OPT-OUT OVERRIDE ──

        if msg.conversation_type == "business" and msg.business_id:
            user_hist = self.repo.get_user_business_history(msg.user_id, msg.business_id)
            if user_hist:
                if message_type == "promotion" and (not user_hist.allows_promotions or user_hist.promotions_opted_out_at):
                    action = "mute"
                    reason = "Safety gate: User has opted out of promotions from this business."
                    return action, message_type, reason

        # ── PHASE 3: NOTIFY UPGRADES (digest → notify when warranted) ──

        if action == "digest":

            # 3a. Verified business update about user's own activity → notify
            #     Only for business_update type (not event, not feedback/surveys)
            if msg.conversation_type == "business" and msg.business_id and message_type == "business_update":
                biz = self.repo.get_business(msg.business_id)
                user_hist = self.repo.get_user_business_history(msg.user_id, msg.business_id)
                if biz and biz.verified and user_hist and user_hist.activity_count_180d > 0:
                    # Exclude feedback/survey/rating requests — those stay as digest
                    feedback_keywords = ["feedback", "rate", "review", "survey", "experience", "how was"]
                    msg_lower = (msg.message_text or "").lower()
                    is_feedback = any(kw in msg_lower for kw in feedback_keywords)
                    if not is_feedback:
                        action = "notify"
                        reason += " [Upgraded to notify: verified business with recent user activity]"

            # 3b. Group admin sending urgent update → notify
            #     Only upgrade for urgent type; events are left to the LLM's judgment
            if msg.conversation_type == "group" and msg.group_id and msg.sender_user_id:
                sender_member = self.repo.get_group_member(msg.group_id, msg.sender_user_id)
                user_member = self.repo.get_group_member(msg.group_id, msg.user_id)
                if sender_member and sender_member.role == "admin":
                    if user_member and not user_member.group_muted_by_user:
                        if message_type == "urgent":
                            action = "notify"
                            reason += " [Upgraded to notify: urgent admin message in active group]"

            # 3c. Direct @mention of user → notify
            if msg.message_text and f"@{msg.user_id}" in msg.message_text:
                if message_type in ("personal", "urgent", "event"):
                    action = "notify"
                    reason += " [Upgraded to notify: user directly @mentioned]"

        # ── PHASE 4: SAFETY DOWNGRADES ──

        # 4a. Group Mute Override
        if msg.conversation_type == "group" and msg.group_id:
            member = self.repo.get_group_member(msg.group_id, msg.user_id)
            if member and member.group_muted_by_user:
                # Check if user is @mentioned
                is_mentioned = msg.message_text and f"@{msg.user_id}" in msg.message_text
                if action == "notify" and message_type not in ("urgent",) and not is_mentioned:
                    action = "digest"
                    reason += " [Downgraded to digest: user has muted this group]"

        # 4b. Do-Not-Disturb (DND) Window
        user = self.repo.get_user(msg.user_id)
        if user and user.do_not_disturb_window:
            dnd = user.do_not_disturb_window
            if "-" in dnd:
                start_str, end_str = dnd.split("-")
                try:
                    created_dt = datetime.strptime(msg.created_at, "%Y-%m-%d %H:%M:%S")
                    msg_time = created_dt.time()
                    
                    start_time = datetime.strptime(start_str.strip(), "%H:%M").time()
                    end_time = datetime.strptime(end_str.strip(), "%H:%M").time()
                    
                    is_in_dnd = False
                    if start_time <= end_time:
                        is_in_dnd = start_time <= msg_time <= end_time
                    else:
                        is_in_dnd = msg_time >= start_time or msg_time <= end_time
                        
                    if is_in_dnd and action == "notify" and message_type != "urgent":
                        action = "digest"
                        reason += f" [Downgraded to digest: DND window {dnd}]"
                except Exception:
                    pass

        return action, message_type, reason
