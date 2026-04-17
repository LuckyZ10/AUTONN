from typing import Dict


class WechatAdapter:
    def to_internal(self, message: Dict) -> Dict:
        return {
            "user_id": message["user_id"],
            "content": message["content"],
            "type": message.get("type", "text"),
            "timestamp": message.get("timestamp", 0),
        }

    def to_external(self, user_id: str, content: str) -> Dict:
        return {
            "user_id": user_id,
            "content": content,
            "type": "text",
        }
