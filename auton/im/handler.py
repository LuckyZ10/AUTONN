import time
from collections import defaultdict
from typing import Dict, List, Optional


class ChatHandler:
    def __init__(self, max_history: int = 50, timeout_seconds: int = 1800):
        self.max_history = max_history
        self.timeout_seconds = timeout_seconds
        self._sessions: Dict[str, List[Dict]] = defaultdict(list)
        self._last_active: Dict[str, float] = {}

    def add_message(self, user_id: str, role: str, content: str):
        self._sessions[user_id].append({"role": role, "content": content})
        self._last_active[user_id] = time.time()
        if len(self._sessions[user_id]) > self.max_history:
            self._sessions[user_id] = self._sessions[user_id][-self.max_history:]

    def get_history(self, user_id: str) -> List[Dict]:
        return self._sessions.get(user_id, [])

    def handle_special_command(self, user_id: str, text: str) -> Optional[Dict]:
        if not text.startswith("/"):
            return None
        cmd = text.strip().lower()
        if cmd == "/status":
            return {"type": "status", "message": "No active experiments."}
        elif cmd == "/help":
            return {
                "type": "help",
                "message": "/status - Check experiment status\n/report <id> - Get report\n/stop - Stop current experiment\n/help - Show this help",
            }
        return None

    def cleanup_expired(self):
        now = time.time()
        expired = [
            uid for uid, ts in self._last_active.items()
            if now - ts > self.timeout_seconds
        ]
        for uid in expired:
            self._sessions.pop(uid, None)
            self._last_active.pop(uid, None)
