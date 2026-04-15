import json
from typing import Any, Dict, List, Optional

import anthropic

from auton.config import Settings


class AnthropicCodingClient:
    """Anthropic-compatible client for Zhipu proxy (same config as Claude Code)."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()
        self._client = anthropic.Anthropic(
            api_key=self.settings.anthropic_api_key,
            base_url=self.settings.anthropic_base_url,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        # Extract system message for Anthropic top-level system param
        system_text = ""
        filtered_messages = []
        for m in messages:
            if m.get("role") == "system":
                system_text = m.get("content", "")
            else:
                filtered_messages.append(m)

        anthropic_messages = self._convert_messages(filtered_messages)
        anthropic_tools = self._convert_tools(tools) if tools else []

        kwargs: Dict[str, Any] = {
            "model": self.settings.anthropic_model,
            "messages": anthropic_messages,
            "max_tokens": self.settings.anthropic_max_tokens,
            "temperature": temperature,
        }
        if system_text:
            kwargs["system"] = system_text
        if anthropic_tools:
            kwargs["tools"] = anthropic_tools

        response = self._client.messages.create(**kwargs)
        return self._parse_response(response)

    @staticmethod
    def _convert_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert OpenAI-style tool schemas to Anthropic format."""
        result = []
        for t in tools:
            func = t.get("function", {})
            result.append(
                {
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                }
            )
        return result

    @staticmethod
    def _convert_messages(messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Convert OpenAI-style messages (with possible tool_calls / tool) to Anthropic format."""
        result = []
        for m in messages:
            role = m["role"]
            content = m.get("content", "")
            if role == "tool":
                # Anthropic uses role="user" with content type="tool_result"
                result.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id", ""),
                                "content": content,
                            }
                        ],
                    }
                )
            elif role == "assistant" and m.get("tool_calls"):
                # Anthropic assistant message with tool_use blocks
                content_blocks = []
                if content:
                    content_blocks.append({"type": "text", "text": content})
                for tc in m["tool_calls"]:
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["function"]["name"],
                            "input": json.loads(tc["function"]["arguments"]),
                        }
                    )
                result.append({"role": "assistant", "content": content_blocks})
            else:
                # user / plain assistant (system already filtered out by caller)
                result.append({"role": role, "content": content})
        return result

    @staticmethod
    def _parse_response(response) -> Dict[str, Any]:
        text_parts = []
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input, ensure_ascii=False),
                        },
                    }
                )
        return {
            "role": "assistant",
            "content": "\n".join(text_parts),
            "tool_calls": tool_calls if tool_calls else None,
        }
