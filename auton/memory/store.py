from typing import List


try:
    from mem0 import Memory
except ImportError:
    Memory = None


class MemoryStore:
    def __init__(self, client=None):
        if client is not None:
            self._client = client
        else:
            if Memory is None:
                raise RuntimeError("mem0ai is not installed")
            self._client = Memory()

    def add(self, message: str, agent_id: str):
        self._client.add(message, user_id=agent_id)

    def search(self, query: str, agent_id: str) -> List[dict]:
        result = self._client.search(query, user_id=agent_id)
        return result.get("results", [])

    def add_shared(self, message: str):
        self._client.add(message, user_id="shared", metadata={"scope": "global"})

    def search_shared(self, query: str) -> List[dict]:
        result = self._client.search(query, user_id="shared")
        return result.get("results", [])
