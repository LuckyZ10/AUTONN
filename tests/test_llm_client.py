import os

import pytest

from auton.config import Settings
from auton.llm import ZhipuCodingClient


@pytest.mark.skipif(
    not os.environ.get("RUN_LIVE_LLM_TESTS"),
    reason="Live LLM tests disabled (set RUN_LIVE_LLM_TESTS=1)",
)
def test_zhipu_client_chat():
    client = ZhipuCodingClient()
    response = client.chat(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello in one word."},
        ]
    )
    assert response["role"] == "assistant"
    assert response["content"] is not None


def test_zhipu_client_tool_calling_mock(mocker):
    mock_openai_cls = mocker.patch("auton.llm.client.OpenAI")
    mock_client = mocker.MagicMock()
    mock_create = mock_client.chat.completions.create
    mock_openai_cls.return_value = mock_client

    mock_choice = mocker.MagicMock()
    mock_choice.message.role = "assistant"
    mock_choice.message.content = None
    tool_call = mocker.MagicMock()
    tool_call.id = "call_1"
    tool_call.type = "function"
    tool_call.function.name = "run_search"
    tool_call.function.arguments = '{"experiment_id": "exp_001"}'
    mock_choice.message.tool_calls = [tool_call]
    mock_create.return_value.choices = [mock_choice]

    settings = Settings(zhipu_api_key="fake-key")
    client = ZhipuCodingClient(settings=settings)
    response = client.chat(
        messages=[{"role": "user", "content": "run an experiment"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "run_search",
                    "description": "Run model search",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )
    assert response["tool_calls"][0]["function"]["name"] == "run_search"
    assert (
        response["tool_calls"][0]["function"]["arguments"]
        == '{"experiment_id": "exp_001"}'
    )
