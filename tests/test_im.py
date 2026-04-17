import time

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
