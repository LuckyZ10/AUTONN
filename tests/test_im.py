import time

import pytest

from auton.im.handler import ChatHandler


def test_handler_stores_conversation():
    handler = ChatHandler(max_history=5)
    handler.add_message("user1", "user", "hello")
    handler.add_message("user1", "assistant", "hi there")
    history = handler.get_history("user1")
    assert len(history) == 2
    assert history[0]["content"] == "hello"


def test_handler_max_history():
    handler = ChatHandler(max_history=3)
    for i in range(5):
        handler.add_message("user1", "user", f"msg{i}")
    history = handler.get_history("user1")
    assert len(history) == 3
    assert history[0]["content"] == "msg2"


def test_handler_special_command_status():
    handler = ChatHandler()
    result = handler.handle_special_command("user1", "/status")
    assert "status" in result["type"]


def test_handler_special_command_help():
    handler = ChatHandler()
    result = handler.handle_special_command("user1", "/help")
    assert "help" in result["type"]


def test_handler_unknown_command():
    handler = ChatHandler()
    result = handler.handle_special_command("user1", "/unknown")
    assert result is None


def test_handler_cleanup_expired():
    handler = ChatHandler(timeout_seconds=0)
    handler.add_message("user1", "user", "hello")
    time.sleep(0.1)
    handler.cleanup_expired()
    assert handler.get_history("user1") == []


def test_adapter_message_conversion():
    from auton.im.wechat_adapter import WechatAdapter
    adapter = WechatAdapter()
    incoming = {"user_id": "wx123", "content": "hello", "type": "text", "timestamp": 1234567890}
    internal = adapter.to_internal(incoming)
    assert internal["user_id"] == "wx123"
    assert internal["content"] == "hello"

    reply = adapter.to_external("wx123", "response text")
    assert reply["user_id"] == "wx123"
    assert reply["content"] == "response text"


@pytest.mark.asyncio
async def test_handler_process_message():
    from unittest.mock import AsyncMock
    from auton.im.handler import ChatHandler

    orch = AsyncMock()
    orch.chat.return_value = "test reply"
    handler = ChatHandler(orchestrator=orch)

    reply = await handler.process_message("user1", "hello")
    assert reply == "test reply"
    orch.chat.assert_called_once()
    history = handler.get_history("user1")
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_handler_process_message_no_orchestrator():
    from auton.im.handler import ChatHandler

    handler = ChatHandler(orchestrator=None)
    reply = await handler.process_message("user1", "hello")
    assert reply == "No orchestrator configured."


@pytest.mark.asyncio
async def test_handler_special_commands_status_report():
    from unittest.mock import AsyncMock
    from auton.im.handler import ChatHandler

    orch = AsyncMock()
    handler = ChatHandler(orchestrator=orch)

    reply = await handler.process_message("user1", "/status")
    assert "No active experiments" in reply
    orch.chat.assert_not_called()


def test_handler_file_upload(tmp_path):
    from auton.im.handler import ChatHandler

    handler = ChatHandler()
    result = handler.handle_file_upload(
        user_id="user1",
        filename="test.csv",
        content=b"col1,col2\n1,2",
        upload_dir=tmp_path / "uploads",
    )
    assert result["filename"] == "test.csv"
    assert "test.csv" in result["saved_path"]
    saved = tmp_path / "uploads" / "test.csv"
    assert saved.exists()
    assert saved.read_bytes() == b"col1,col2\n1,2"
    history = handler.get_history("user1")
    assert any("uploaded file" in m["content"] for m in history)
