import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


class ChatHandler:
    def __init__(self, orchestrator=None, max_history: int = 50, timeout_seconds: int = 1800):
        self.orchestrator = orchestrator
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

    async def process_message(self, user_id: str, text: str) -> str:
        cmd_result = self.handle_special_command(user_id, text)
        if cmd_result:
            return cmd_result["message"]

        self.add_message(user_id, "user", text)

        if self.orchestrator is None:
            return "No orchestrator configured."

        history = self.get_history(user_id)
        reply = await self.orchestrator.chat(history)
        self.add_message(user_id, "assistant", reply)
        return reply

    def handle_file_upload(self, user_id: str, filename: str, content: bytes, upload_dir: Path) -> Dict[str, Any]:
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_path = upload_dir / filename
        saved_path.write_bytes(content)
        self.add_message(user_id, "user", f"User uploaded file: {filename} at {saved_path}")
        return {"saved_path": str(saved_path), "filename": filename}

    def cleanup_expired(self):
        now = time.time()
        expired = [
            uid for uid, ts in self._last_active.items()
            if now - ts > self.timeout_seconds
        ]
        for uid in expired:
            self._sessions.pop(uid, None)
            self._last_active.pop(uid, None)
