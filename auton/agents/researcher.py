from typing import Dict, List, Optional
from auton.memory.store import MemoryStore
from auton.tools.research.arxiv_search import ArxivSearcher


class ResearcherAgent:
    """Researches papers and models for the current ML task."""

    def __init__(self, memory: MemoryStore):
        self.memory = memory
        self.searcher = ArxivSearcher()

    def search_papers(self, query: str, max_results: int = 10) -> List[Dict]:
        """Search arXiv for relevant papers."""
        papers = self.searcher.search(query, max_results=max_results)
        self.memory.add(
            f"Searched arXiv for '{query}', found {len(papers)} papers",
            agent_id="researcher",
        )
        return papers

    def suggest_models(self, task_type: str, data_profile: Optional[Dict] = None) -> List[Dict]:
        """Suggest models based on task type and data profile."""
        model_suggestions = {
            "classification": [
                {"name": "LightGBM", "reason": "Fast, handles mixed types well", "paper": None},
                {"name": "XGBoost", "reason": "Strong baseline for tabular data", "paper": None},
                {"name": "CatBoost", "reason": "Good with categorical features", "paper": None},
                {"name": "TabNet", "reason": "Attention-based neural net for tabular", "paper": "Arik & Pfister 2021"},
                {"name": "FT-Transformer", "reason": "Feature Tokenizer Transformer", "paper": "Gorishniy et al. 2021"},
            ],
            "regression": [
                {"name": "LightGBM", "reason": "Fast gradient boosting", "paper": None},
                {"name": "XGBoost", "reason": "Strong regression baseline", "paper": None},
                {"name": "TabNet", "reason": "Neural approach for regression", "paper": "Arik & Pfister 2021"},
            ],
            "timeseries": [
                {"name": "PatchTST", "reason": "Patch-based Transformer for time series", "paper": "Nie et al. 2023"},
                {"name": "iTransformer", "reason": "Inverted Transformer for time series", "paper": "Liu et al. 2024"},
                {"name": "Chronos", "reason": "Amazon's foundation model for time series", "paper": "Rasul et al. 2024"},
                {"name": "TimeMixer", "reason": "Multi-scale mixing for time series", "paper": "Wang et al. 2024"},
                {"name": "TFT", "reason": "Temporal Fusion Transformer", "paper": "Lim et al. 2021"},
            ],
        }
        
        suggestions = model_suggestions.get(task_type, model_suggestions["classification"])
        self.memory.add(
            f"Suggested {len(suggestions)} models for task_type={task_type}",
            agent_id="researcher",
        )
        return suggestions

    def evaluate_feasibility(self, model_name: str, data_profile: Dict) -> Dict:
        """Evaluate if a model is feasible given the data constraints."""
        n_rows = data_profile.get("n_rows", 0)
        n_columns = data_profile.get("n_columns", 0)
        
        # Simple heuristic rules
        issues = []
        score = 1.0
        
        if "Transformer" in model_name or "TabNet" in model_name:
            if n_rows < 1000:
                issues.append(f"{model_name} typically needs >1000 rows, have {n_rows}")
                score -= 0.3
        
        if "Deep" in model_name or "Neural" in model_name:
            if n_rows < 500:
                issues.append(f"Deep model may underfit with {n_rows} rows")
                score -= 0.2
        
        return {
            "model": model_name,
            "feasible": score > 0.5,
            "score": max(score, 0.0),
            "issues": issues,
            "recommendation": "proceed" if score > 0.5 else "consider simpler model",
        }
