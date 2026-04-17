import importlib.util
import os

import pytest

from auton.cli import chat_mode

has_mem0 = importlib.util.find_spec("mem0ai") is not None


@pytest.mark.skipif(not has_mem0, reason="mem0ai not installed")
@pytest.mark.asyncio
async def test_chat_mode_exits_on_quit(mocker, tmp_path):
    os.environ["ZHIPU_API_KEY"] = "zhipu-key"

    mock_input = mocker.patch("builtins.input", side_effect=["hello", "quit"])

    # Mock OrchestratorAgent.chat to avoid real LLM calls
    mock_chat = mocker.patch(
        "auton.cli.OrchestratorAgent.chat", return_value="Hi there!"
    )

    await chat_mode(
        data_path="",
        target="",
        timestamp="",
        id_column="id",
        output_dir=str(tmp_path),
    )

    assert mock_input.call_count == 2
    assert mock_chat.call_count == 1
    mock_chat.assert_called_with([{"role": "user", "content": "hello"}])


def test_cli_im_subcommand_exists():
    import sys

    from auton.cli import main

    old_argv = sys.argv
    sys.argv = ["auton", "im", "--help"]
    try:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
    finally:
        sys.argv = old_argv
