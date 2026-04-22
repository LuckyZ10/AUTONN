import argparse
import asyncio
import json
from pathlib import Path
from typing import List

from auton.agents.orchestrator import OrchestratorAgent
from auton.config import Settings
from auton.memory.store import MemoryStore


def print_banner():
    print("=" * 60)
    print("  AUTONN - Automated Data Research Agent")
    print("  Model: glm-5.1  |  Type 'quit' or '/q' to exit")
    print("=" * 60)


def save_conversation(history: List[dict], output_dir: Path, experiment_id: str):
    log_path = output_dir / "logs" / "conversation.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        for msg in history:
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")


async def chat_mode(
    data_path: str, target: str, timestamp: str, id_column: str, output_dir: str
):
    Settings()
    memory = MemoryStore()
    orch = OrchestratorAgent(
        memory=memory,
        output_dir=Path(output_dir),
    )

    # Optional: auto-run a baseline experiment if data is provided
    if data_path:
        print(f"[Auto-loading dataset: {data_path}]")
        memory.add(
            f"User provided dataset {data_path}, target={target}, timestamp={timestamp}, id={id_column}",
            agent_id="orchestrator",
        )

    print_banner()
    conversation: List[dict] = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "/q"):
            print("Goodbye!")
            break

        # Inject dataset context if available and user hasn't specified paths
        if data_path and "data_path" not in user_input.lower():
            system_hint = (
                f"(Context: dataset is at {data_path}, target={target}, "
                f"timestamp={timestamp}, id_column={id_column})"
            )
            full_input = f"{system_hint}\n{user_input}"
        else:
            full_input = user_input

        conversation.append({"role": "user", "content": full_input})
        print("\nAgent: ", end="", flush=True)

        try:
            reply = await orch.chat([{"role": "user", "content": full_input}])
        except Exception as e:
            reply = f"Error: {e}"

        print(reply)
        conversation.append({"role": "assistant", "content": reply})
        save_conversation(
            conversation[-2:],
            Path(output_dir),
            getattr(orch, "last_experiment_id", "general"),
        )


def main():
    parser = argparse.ArgumentParser(
        description="AUTONN - Automated Data Research Agent"
    )
    subparsers = parser.add_subparsers(dest="command")

    # Chat / REPL mode
    chat_parser = subparsers.add_parser("chat", help="Interactive chat with the agent")
    chat_parser.add_argument("--data", help="Path to CSV data file (optional)")
    chat_parser.add_argument("--target", help="Target column name")
    chat_parser.add_argument("--timestamp", help="Timestamp column name")
    chat_parser.add_argument("--id-column", default="id", help="ID column name")
    chat_parser.add_argument(
        "--output-dir", default="./experiments", help="Output directory"
    )

    # One-shot experiment mode (legacy)
    exp_parser = subparsers.add_parser("experiment", help="Run a one-off experiment")
    exp_parser.add_argument("--data", required=True, help="Path to CSV data file")
    exp_parser.add_argument("--target", required=True, help="Target column name")
    exp_parser.add_argument("--timestamp", required=True, help="Timestamp column name")
    exp_parser.add_argument("--id-column", default="id", help="ID column name")
    exp_parser.add_argument(
        "--preset", default="medium_quality", help="AutoGluon preset"
    )
    exp_parser.add_argument(
        "--time-limit", type=int, default=300, help="Time limit per model in seconds"
    )
    exp_parser.add_argument(
        "--output-dir", default="./experiments", help="Output directory"
    )

    # Auto-research mode
    auto_parser = subparsers.add_parser("auto", help="Run automated research loop")
    auto_parser.add_argument("--data", required=True, help="Path to CSV data file")
    auto_parser.add_argument("--target", required=True, help="Target column name")
    auto_parser.add_argument("--timestamp", help="Timestamp column (for time series)")
    auto_parser.add_argument("--id-column", default="id", help="ID column name")
    auto_parser.add_argument("--max-iterations", type=int, default=2, help="Max research iterations")
    auto_parser.add_argument("--preset", default="medium_quality", help="Quality preset")
    auto_parser.add_argument("--time-limit", type=int, default=300, help="Time limit per model (seconds)")
    auto_parser.add_argument("--output-dir", default="./experiments", help="Output directory")

    # IM (WeChat) integration mode
    im_parser = subparsers.add_parser("im", help="Start IM (WeChat) integration")
    im_parser.add_argument("--adapter", default="hermes", help="IM adapter type")
    im_parser.add_argument("--config", default="configs/im.json", help="IM config path")

    args = parser.parse_args()

    if args.command == "chat":
        asyncio.run(
            chat_mode(
                data_path=args.data,
                target=args.target,
                timestamp=args.timestamp,
                id_column=args.id_column,
                output_dir=args.output_dir,
            )
        )
    elif args.command == "experiment":
        Settings()
        memory = MemoryStore()
        orch = OrchestratorAgent(memory=memory, output_dir=Path(args.output_dir))
        result = orch.run_experiment(
            data_path=Path(args.data),
            target=args.target,
            timestamp=args.timestamp,
            id_column=args.id_column,
            preset=args.preset,
            time_limit=args.time_limit,
        )
        print(f"Experiment completed: {result['experiment_id']}")
        print(f"Best model: {result['search_result']['best_model']}")
        print(f"Output: {result['output_dir']}")
    elif args.command == "auto":
        memory = MemoryStore()
        orch = OrchestratorAgent(memory=memory, output_dir=Path(args.output_dir))
        result = orch.auto_research(
            data_path=args.data,
            target=args.target,
            timestamp=args.timestamp,
            id_column=args.id_column,
            max_iterations=args.max_iterations,
            preset=args.preset,
            time_limit=args.time_limit,
        )
        print(f"Task Type: {result['task_type']}")
        print(f"Iterations: {result['total_iterations']}")
        for exp in result.get("experiments", []):
            print(f"  Experiment {exp['experiment_id']}: best_model={exp['search_result'].get('best_model')}")
        if result.get("report_path"):
            print(f"Report: {result['report_path']}")
    elif args.command == "im":
        from auton.im import ChatHandler, WechatAdapter

        memory = MemoryStore()
        orch = OrchestratorAgent(memory=memory, output_dir=Path("./experiments"))
        handler = ChatHandler(orchestrator=orch)
        adapter = WechatAdapter()  # noqa: F841
        upload_dir = Path("./experiments/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        print(f"AUTONN IM mode — adapter={args.adapter}")
        print("Type messages (Ctrl+C to exit)")
        try:
            while True:
                try:
                    user_input = input("\nUser: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nIM session ended.")
                    break
                if not user_input:
                    continue
                reply = asyncio.run(handler.process_message("cli_user", user_input))
                print(f"\nBot: {reply}")
        except KeyboardInterrupt:
            print("\nIM session ended.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
