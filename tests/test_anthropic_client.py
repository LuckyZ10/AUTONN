import json

import pytest

from auton.config import Settings
from auton.llm import AnthropicCodingClient


def test_anthropic_client_message_conversion():
    settings = Settings(
        anthropic_api_key="fake-key",
        zhipu_api_key="zhipu-key",
    )
    client = AnthropicCodingClient(settings=settings)

    # Test basic messages
    openai_msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
    ]
    anthropic_msgs = client._convert_messages(openai_msgs)
    assert anthropic_msgs[0]["role"] == "system"
    assert anthropic_msgs[1]["role"] == "user"

    # Test tool -> tool_result conversion
    openai_msgs_with_tool = [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": '{"result": 42}',
        }
    ]
    anthropic_msgs_tool = client._convert_messages(openai_msgs_with_tool)
    assert anthropic_msgs_tool[0]["role"] == "user"
    assert anthropic_msgs_tool[0]["content"][0]["type"] == "tool_result"
    assert anthropic_msgs_tool[0]["content"][0]["tool_use_id"] == "call_1"

    # Test assistant with tool_calls -> tool_use blocks
    openai_msgs_assistant = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_search",
                        "arguments": '{"experiment_id": "exp_001"}',
                    },
                }
            ],
        }
    ]
    anthropic_msgs_assistant = client._convert_messages(openai_msgs_assistant)
    assert anthropic_msgs_assistant[0]["role"] == "assistant"
    assert anthropic_msgs_assistant[0]["content"][0]["type"] == "tool_use"
    assert anthropic_msgs_assistant[0]["content"][0]["name"] == "run_search"
    assert (
        anthropic_msgs_assistant[0]["content"][0]["input"]["experiment_id"] == "exp_001"
    )


def test_anthropic_client_tool_conversion():
    settings = Settings(
        anthropic_api_key="fake-key",
        zhipu_api_key="zhipu-key",
    )
    client = AnthropicCodingClient(settings=settings)
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "run_search",
                "description": "Run model search",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    anthropic_tools = client._convert_tools(openai_tools)
    assert anthropic_tools[0]["name"] == "run_search"
    assert anthropic_tools[0]["description"] == "Run model search"
    assert anthropic_tools[0]["input_schema"] == {"type": "object", "properties": {}}


def test_anthropic_client_parse_response():
    class FakeBlockText:
        type = "text"
        text = "Hello world"

    class FakeBlockTool:
        type = "tool_use"
        id = "call_1"
        name = "run_search"
        input = {"experiment_id": "exp_001"}

    class FakeResponse:
        content = [FakeBlockText(), FakeBlockTool()]

    settings = Settings(
        anthropic_api_key="fake-key",
        zhipu_api_key="zhipu-key",
    )
    client = AnthropicCodingClient(settings=settings)
    parsed = client._parse_response(FakeResponse())
    assert parsed["role"] == "assistant"
    assert parsed["content"] == "Hello world"
    assert parsed["tool_calls"][0]["function"]["name"] == "run_search"
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {
        "experiment_id": "exp_001"
    }
