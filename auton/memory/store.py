import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


class MemoryStore:
    def __init__(self, client=None, store_dir: Optional[str] = None):
        # client param kept for backwards compat with tests, ignored
        self._store_dir = Path(store_dir) if store_dir else None
        if self._store_dir:
            self._store_dir.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[str, List[Dict]] = defaultdict(list)

    def add(self, message: str, agent_id: str):
        entry = {
            "message": message,
            "agent_id": agent_id,
            "timestamp": datetime.now().isoformat(),
        }
        self._entries[agent_id].append(entry)
        self._persist(entry)

    def search(self, query: str, agent_id: str) -> List[dict]:
        results = []
        for entry in self._entries.get(agent_id, []):
            if query.lower() in entry["message"].lower():
                results.append(entry)
        return results

    def add_shared(self, message: str):
        self.add(message, agent_id="shared")

    def search_shared(self, query: str) -> List[dict]:
        return self.search(query, agent_id="shared")

    def _persist(self, entry: Dict):
        if not self._store_dir:
            return
        log_file = self._store_dir / f"{entry['agent_id']}.jsonl"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
