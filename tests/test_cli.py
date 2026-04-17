import os
import sys

import pytest

from auton.cli import chat_mode


@pytest.mark.asyncio
async def test_chat_mode_exits_on_quit(mocker, tmp_path):
    os.environ["LLM_API_KEY"] = "test-key"

    mocker.patch("auton.agents.orchestrator.LLMClient")
    mock_input = mocker.patch("builtins.input", side_effect=["hello", "quit"])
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
    from auton.cli import main

    old_argv = sys.argv
    sys.argv = ["auton", "im", "--help"]
    try:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
    finally:
        sys.argv = old_argv
