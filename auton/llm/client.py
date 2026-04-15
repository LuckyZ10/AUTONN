from typing import Any, Dict, List, Optional

from openai import OpenAI

from auton.config import Settings


class ZhipuCodingClient:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()
        self._client = OpenAI(
            api_key=self.settings.zhipu_api_key,
            base_url=self.settings.zhipu_base_url,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": self.settings.zhipu_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self._client.chat.completions.create(**kwargs)
        return self._parse_response(response)

    @staticmethod
    def _parse_response(response) -> Dict[str, Any]:
        choice = response.choices[0]
        message = choice.message
        result: Dict[str, Any] = {
            "role": message.role,
            "content": message.content,
        }
        if getattr(message, "tool_calls", None):
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]
        return result
