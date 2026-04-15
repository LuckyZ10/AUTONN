from pathlib import Path
from typing import Dict, List, Optional
from auton.memory.store import MemoryStore
from auton.tools.analysis.evaluator import ModelEvaluator
from auton.tools.analysis.report_generator import ReportGenerator


class AnalystAgent:
    """Analyzes experiment results and generates reports."""

    def __init__(self, memory: MemoryStore):
        self.memory = memory
        self.evaluator = ModelEvaluator()
        self.report_gen = ReportGenerator()

    def evaluate_experiment(self, experiment_dir: Path) -> Dict:
        """Load and evaluate a completed experiment."""
        experiment_dir = Path(experiment_dir)
        
        # Try to load experiment config/results
        config_path = experiment_dir / "config.json"
        results_path = experiment_dir / "results.json"
        
        summary = {
            "experiment_dir": str(experiment_dir),
            "has_config": config_path.exists(),
            "has_results": results_path.exists(),
        }
        
        if results_path.exists():
            import json
            with open(results_path) as f:
                results = json.load(f)
            summary["results"] = results
        
        self.memory.add(
            f"Evaluated experiment at {experiment_dir}",
            agent_id="analyst",
        )
        return summary

    def generate_report(self, experiment_id: str, results: Dict, output_dir: Path) -> Path:
        """Generate HTML report for experiment."""
        report_path = self.report_gen.generate(experiment_id, results, output_dir)
        self.memory.add(
            f"Generated report for {experiment_id} at {report_path}",
            agent_id="analyst",
        )
        return report_path

    def compare_experiments(self, experiment_results: List[Dict]) -> Dict:
        """Compare multiple experiments."""
        comparison = self.evaluator.compare_models(experiment_results)
        self.memory.add(
            f"Compared {len(experiment_results)} experiments. Best: {comparison.get('best_model', 'N/A')}",
            agent_id="analyst",
        )
        return comparison
