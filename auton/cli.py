import argparse
from pathlib import Path

from auton.agents.orchestrator import OrchestratorAgent
from auton.config import Settings
from auton.memory.store import MemoryStore


def main():
    parser = argparse.ArgumentParser(
        description="AUTONN - Automated Data Research Agent"
    )
    parser.add_argument("--data", required=True, help="Path to CSV data file")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--timestamp", required=True, help="Timestamp column name")
    parser.add_argument("--id-column", default="id", help="ID column name")
    parser.add_argument("--preset", default="medium_quality", help="AutoGluon preset")
    parser.add_argument(
        "--time-limit", type=int, default=300, help="Time limit per model in seconds"
    )
    parser.add_argument(
        "--output-dir", default="./experiments", help="Output directory"
    )
    args = parser.parse_args()

    settings = Settings()
    memory = MemoryStore()
    orchestrator = OrchestratorAgent(
        memory=memory,
        output_dir=Path(args.output_dir),
    )
    result = orchestrator.run_experiment(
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


if __name__ == "__main__":
    main()
