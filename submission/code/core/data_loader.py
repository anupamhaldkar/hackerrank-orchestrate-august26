import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import os


@dataclass
class User:
    user_id: str
    do_not_disturb_window: str
    messages_opened_30d: int
    messages_replied_30d: int
    notifications_dismissed_30d: int
    messages_reported_30d: int


@dataclass
class Group:
    group_id: str
    group_name: str
    group_type: str
    member_count: int
    admin_count: int
    created_at: str
    messages_30d: int


@dataclass
class GroupMember:
    group_id: str
    user_id: str
    role: str
    joined_at: str
    messages_sent_30d: int
    messages_read_30d: int
    replies_sent_30d: int
    notifications_dismissed_30d: int
    group_muted_by_user: bool


@dataclass
class BusinessAccount:
    business_id: str
    display_name: str
    brand_name: str
    category: str
    verified: bool
    official_domain: str
    domain_used_by_sender: str
    account_age_days: int
    messages_sent_30d: int
    user_reports_30d: int
    domain_used_by_sender_age_days: int


@dataclass
class UserBusinessHistory:
    user_id: str
    business_id: str
    why_user_knows_account: str
    last_activity_at: str
    allows_promotions: bool
    promotions_opted_out_at: str
    activity_count_180d: int
    messages_opened_30d: int
    messages_dismissed_30d: int
    messages_replied_30d: int
    last_reply_at: str


@dataclass
class MessageRow:
    message_id: str
    user_id: str
    conversation_type: str
    group_id: str
    business_id: str
    sender_user_id: str
    created_at: str
    message_text: str
    media_type: str
    media_id: str
    forwarded_count: int


@dataclass
class MessageHistoryItem:
    message_id: str
    user_id: str
    conversation_type: str
    group_id: str
    business_id: str
    sender_user_id: str
    created_at: str
    message_text: str
    media_type: str
    media_id: str
    forwarded_count: int


@dataclass
class MessageEvent:
    user_id: str
    message_id: str
    message_opened: bool
    message_replied: bool
    reaction_time_minutes: float
    notification_dismissed: bool
    muted_after_message: bool
    message_reported: bool


@dataclass
class DailyNotificationSummary:
    user_id: str
    date: str
    notifications_sent: int
    notifications_dismissed: int


class DatasetRepository:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        
        self.users: Dict[str, User] = {}
        self.groups: Dict[str, Group] = {}
        self.group_members: Dict[str, Dict[str, GroupMember]] = {}  # group_id -> {user_id -> GroupMember}
        self.businesses: Dict[str, BusinessAccount] = {}
        self.user_business_history: Dict[str, Dict[str, UserBusinessHistory]] = {}  # user_id -> {business_id -> UserBusinessHistory}
        
        self.message_history: List[MessageHistoryItem] = []
        self.message_events: Dict[str, Dict[str, MessageEvent]] = {}  # user_id -> {message_id -> MessageEvent}
        self.daily_notifications: Dict[str, List[DailyNotificationSummary]] = {}  # user_id -> [summaries]
        
        # Indexed history for fast lookups
        self._history_by_user: Dict[str, List[MessageHistoryItem]] = {}
        self._history_by_sender: Dict[str, Dict[str, List[MessageHistoryItem]]] = {}  # user_id -> {sender_id -> [items]}
        self._history_by_group: Dict[str, Dict[str, List[MessageHistoryItem]]] = {}  # user_id -> {group_id -> [items]}
        self._history_by_business: Dict[str, Dict[str, List[MessageHistoryItem]]] = {}  # user_id -> {business_id -> [items]}
        
        self.images: Dict[str, str] = {}  # image_id -> file_path
        self.voice_notes: Dict[str, str] = {}  # voice_note_id -> file_path
        
        self._load_all()
        
    def _to_bool(self, val: str) -> bool:
        return val.strip() in ("1", "true", "True", "yes")

    def _to_int(self, val: str, default: int = 0) -> int:
        try:
            return int(val.strip()) if val.strip() else default
        except ValueError:
            return default

    def _to_float(self, val: str, default: float = 0.0) -> float:
        try:
            return float(val.strip()) if val.strip() else default
        except ValueError:
            return default

    def _load_all(self):
        self._load_users()
        self._load_groups()
        self._load_group_members()
        self._load_businesses()
        self._load_user_business_history()
        self._load_message_history()
        self._load_message_events()
        self._load_media_maps()
        self._load_daily_notifications()
        self._index_history()

    def _load_users(self):
        path = self.dataset_dir / "users.csv"
        if not path.exists(): return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                u = User(
                    user_id=row["user_id"],
                    do_not_disturb_window=row["do_not_disturb_window"],
                    messages_opened_30d=self._to_int(row["messages_opened_30d"]),
                    messages_replied_30d=self._to_int(row["messages_replied_30d"]),
                    notifications_dismissed_30d=self._to_int(row["notifications_dismissed_30d"]),
                    messages_reported_30d=self._to_int(row["messages_reported_30d"])
                )
                self.users[u.user_id] = u

    def _load_groups(self):
        path = self.dataset_dir / "groups.csv"
        if not path.exists(): return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                g = Group(
                    group_id=row["group_id"],
                    group_name=row["group_name"],
                    group_type=row["group_type"],
                    member_count=self._to_int(row["member_count"]),
                    admin_count=self._to_int(row["admin_count"]),
                    created_at=row["created_at"],
                    messages_30d=self._to_int(row["messages_30d"])
                )
                self.groups[g.group_id] = g

    def _load_group_members(self):
        path = self.dataset_dir / "group_members.csv"
        if not path.exists(): return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                gm = GroupMember(
                    group_id=row["group_id"],
                    user_id=row["user_id"],
                    role=row["role"],
                    joined_at=row["joined_at"],
                    messages_sent_30d=self._to_int(row["messages_sent_30d"]),
                    messages_read_30d=self._to_int(row["messages_read_30d"]),
                    replies_sent_30d=self._to_int(row["replies_sent_30d"]),
                    notifications_dismissed_30d=self._to_int(row["notifications_dismissed_30d"]),
                    group_muted_by_user=self._to_bool(row["group_muted_by_user"])
                )
                if gm.group_id not in self.group_members:
                    self.group_members[gm.group_id] = {}
                self.group_members[gm.group_id][gm.user_id] = gm

    def _load_businesses(self):
        path = self.dataset_dir / "business_accounts.csv"
        if not path.exists(): return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                b = BusinessAccount(
                    business_id=row["business_id"],
                    display_name=row["display_name"],
                    brand_name=row["brand_name"],
                    category=row["category"],
                    verified=self._to_bool(row["verified"]),
                    official_domain=row["official_domain"],
                    domain_used_by_sender=row["domain_used_by_sender"],
                    account_age_days=self._to_int(row["account_age_days"]),
                    messages_sent_30d=self._to_int(row["messages_sent_30d"]),
                    user_reports_30d=self._to_int(row["user_reports_30d"]),
                    domain_used_by_sender_age_days=self._to_int(row["domain_used_by_sender_age_days"])
                )
                self.businesses[b.business_id] = b

    def _load_user_business_history(self):
        path = self.dataset_dir / "user_business_history.csv"
        if not path.exists(): return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ubh = UserBusinessHistory(
                    user_id=row["user_id"],
                    business_id=row["business_id"],
                    why_user_knows_account=row["why_user_knows_account"],
                    last_activity_at=row["last_activity_at"],
                    allows_promotions=self._to_bool(row["allows_promotions"]),
                    promotions_opted_out_at=row["promotions_opted_out_at"],
                    activity_count_180d=self._to_int(row["activity_count_180d"]),
                    messages_opened_30d=self._to_int(row["messages_opened_30d"]),
                    messages_dismissed_30d=self._to_int(row["messages_dismissed_30d"]),
                    messages_replied_30d=self._to_int(row["messages_replied_30d"]),
                    last_reply_at=row["last_reply_at"]
                )
                if ubh.user_id not in self.user_business_history:
                    self.user_business_history[ubh.user_id] = {}
                self.user_business_history[ubh.user_id][ubh.business_id] = ubh

    def _load_message_history(self):
        path = self.dataset_dir / "message_history.csv"
        if not path.exists(): return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                mh = MessageHistoryItem(
                    message_id=row["message_id"],
                    user_id=row["user_id"],
                    conversation_type=row["conversation_type"],
                    group_id=row["group_id"],
                    business_id=row["business_id"],
                    sender_user_id=row["sender_user_id"],
                    created_at=row["created_at"],
                    message_text=row["message_text"],
                    media_type=row["media_type"],
                    media_id=row["media_id"],
                    forwarded_count=self._to_int(row["forwarded_count"])
                )
                self.message_history.append(mh)

    def _load_message_events(self):
        path = self.dataset_dir / "message_events.csv"
        if not path.exists(): return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                me = MessageEvent(
                    user_id=row["user_id"],
                    message_id=row["message_id"],
                    message_opened=self._to_bool(row["message_opened"]),
                    message_replied=self._to_bool(row["message_replied"]),
                    reaction_time_minutes=self._to_float(row["reaction_time_minutes"]),
                    notification_dismissed=self._to_bool(row["notification_dismissed"]),
                    muted_after_message=self._to_bool(row["muted_after_message"]),
                    message_reported=self._to_bool(row["message_reported"])
                )
                if me.user_id not in self.message_events:
                    self.message_events[me.user_id] = {}
                self.message_events[me.user_id][me.message_id] = me

    def _load_media_maps(self):
        ipath = self.dataset_dir / "images.csv"
        if ipath.exists():
            with open(ipath, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.images[row["image_id"]] = row["file_path"]
        
        vpath = self.dataset_dir / "voice_notes.csv"
        if vpath.exists():
            with open(vpath, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.voice_notes[row["voice_note_id"]] = row["file_path"]

    def _load_daily_notifications(self):
        path = self.dataset_dir / "daily_notification_summary.csv"
        if not path.exists(): return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dns = DailyNotificationSummary(
                    user_id=row["user_id"],
                    date=row["date"],
                    notifications_sent=self._to_int(row["notifications_sent"]),
                    notifications_dismissed=self._to_int(row["notifications_dismissed"])
                )
                if dns.user_id not in self.daily_notifications:
                    self.daily_notifications[dns.user_id] = []
                self.daily_notifications[dns.user_id].append(dns)

    def _index_history(self):
        """Build indexed lookups for fast history retrieval by user, sender, group, business."""
        for mh in self.message_history:
            uid = mh.user_id
            # By user
            if uid not in self._history_by_user:
                self._history_by_user[uid] = []
            self._history_by_user[uid].append(mh)
            # By sender
            if mh.sender_user_id:
                if uid not in self._history_by_sender:
                    self._history_by_sender[uid] = {}
                if mh.sender_user_id not in self._history_by_sender[uid]:
                    self._history_by_sender[uid][mh.sender_user_id] = []
                self._history_by_sender[uid][mh.sender_user_id].append(mh)
            # By group
            if mh.group_id:
                if uid not in self._history_by_group:
                    self._history_by_group[uid] = {}
                if mh.group_id not in self._history_by_group[uid]:
                    self._history_by_group[uid][mh.group_id] = []
                self._history_by_group[uid][mh.group_id].append(mh)
            # By business
            if mh.business_id:
                if uid not in self._history_by_business:
                    self._history_by_business[uid] = {}
                if mh.business_id not in self._history_by_business[uid]:
                    self._history_by_business[uid][mh.business_id] = []
                self._history_by_business[uid][mh.business_id].append(mh)

    # Accessors
    def get_user(self, user_id: str) -> Optional[User]:
        return self.users.get(user_id)

    def get_group(self, group_id: str) -> Optional[Group]:
        return self.groups.get(group_id)

    def get_group_member(self, group_id: str, user_id: str) -> Optional[GroupMember]:
        return self.group_members.get(group_id, {}).get(user_id)

    def get_business(self, business_id: str) -> Optional[BusinessAccount]:
        return self.businesses.get(business_id)

    def get_user_business_history(self, user_id: str, business_id: str) -> Optional[UserBusinessHistory]:
        return self.user_business_history.get(user_id, {}).get(business_id)

    def get_user_message_history(self, user_id: str, limit: int = 10) -> List[MessageHistoryItem]:
        user_hist = self._history_by_user.get(user_id, [])
        return sorted(user_hist, key=lambda x: x.created_at, reverse=True)[:limit]

    def get_history_by_sender(self, user_id: str, sender_id: str, limit: int = 5) -> List[MessageHistoryItem]:
        items = self._history_by_sender.get(user_id, {}).get(sender_id, [])
        return sorted(items, key=lambda x: x.created_at, reverse=True)[:limit]

    def get_history_by_group(self, user_id: str, group_id: str, limit: int = 5) -> List[MessageHistoryItem]:
        items = self._history_by_group.get(user_id, {}).get(group_id, [])
        return sorted(items, key=lambda x: x.created_at, reverse=True)[:limit]

    def get_history_by_business(self, user_id: str, business_id: str, limit: int = 5) -> List[MessageHistoryItem]:
        items = self._history_by_business.get(user_id, {}).get(business_id, [])
        return sorted(items, key=lambda x: x.created_at, reverse=True)[:limit]

    def get_message_event(self, user_id: str, message_id: str) -> Optional[MessageEvent]:
        return self.message_events.get(user_id, {}).get(message_id)

    def get_user_notification_fatigue(self, user_id: str, last_n_days: int = 7) -> Dict:
        """Returns recent notification fatigue stats."""
        summaries = self.daily_notifications.get(user_id, [])
        recent = sorted(summaries, key=lambda x: x.date, reverse=True)[:last_n_days]
        if not recent:
            return {"avg_sent": 0, "avg_dismissed": 0, "dismiss_rate": 0.0}
        total_sent = sum(s.notifications_sent for s in recent)
        total_dismissed = sum(s.notifications_dismissed for s in recent)
        avg_sent = total_sent / len(recent)
        avg_dismissed = total_dismissed / len(recent)
        dismiss_rate = total_dismissed / total_sent if total_sent > 0 else 0.0
        return {"avg_sent": round(avg_sent, 1), "avg_dismissed": round(avg_dismissed, 1), "dismiss_rate": round(dismiss_rate, 2)}

    def load_messages(self, messages_csv_path: str) -> List[MessageRow]:
        messages = []
        with open(messages_csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                msg = MessageRow(
                    message_id=row["message_id"],
                    user_id=row["user_id"],
                    conversation_type=row["conversation_type"],
                    group_id=row["group_id"],
                    business_id=row["business_id"],
                    sender_user_id=row["sender_user_id"],
                    created_at=row["created_at"],
                    message_text=row["message_text"],
                    media_type=row["media_type"],
                    media_id=row["media_id"],
                    forwarded_count=self._to_int(row["forwarded_count"])
                )
                messages.append(msg)
        return messages

    def get_media_path(self, media_type: str, media_id: str) -> Optional[Path]:
        if media_type == "image":
            rel_path = self.images.get(media_id)
            if rel_path:
                return self.dataset_dir / rel_path
        elif media_type == "voice":
            rel_path = self.voice_notes.get(media_id)
            if rel_path:
                return self.dataset_dir / rel_path
        return None
