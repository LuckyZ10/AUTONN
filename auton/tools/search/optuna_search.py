from pathlib import Path
from typing import Any, Dict, Optional


class OptunaSearch:
    """Optuna-based hyperparameter search for LightGBM."""

    def __init__(self, mode: str = "standalone"):
        assert mode in ("standalone", "refine")
        self.mode = mode

    def run(
        self,
        data_path: Path = None,
        target: str = None,
        task_type: str = "classification",
        n_trials: int = 50,
        patience: int = 20,
        seed: int = 42,
        predictor_path: Optional[Path] = None,
        best_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        import optuna
        import pandas as pd
        from sklearn.model_selection import train_test_split

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        df = pd.read_csv(data_path)
        X = df.drop(columns=[target])
        y = df[target]

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=seed,
            stratify=y if task_type == "classification" else None,
        )

        is_classification = task_type == "classification"
        objective_fn = _make_objective(
            X_train, y_train, X_val, y_val, is_classification, seed
        )

        study = optuna.create_study(
            direction="maximize" if is_classification else "minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(objective_fn, n_trials=n_trials)

        best_score = study.best_value
        metric_name = "accuracy" if is_classification else "rmse"

        return {
            "mode": self.mode,
            "best_params": study.best_params,
            "best_score": best_score,
            "metric": metric_name,
            "n_trials": len(study.trials),
            "status": "completed",
        }


def _make_objective(X_train, y_train, X_val, y_val, is_classification, seed):
    import lightgbm as lgb
    from sklearn.metrics import accuracy_score, mean_squared_error

    def objective(trial):
        params = {
            "objective": "binary" if is_classification else "regression",
            "metric": "binary_logloss" if is_classification else "rmse",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 20, 300),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "n_estimators": trial.suggest_int("n_estimators", 100, 2000),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": seed,
        }

        model = (
            lgb.LGBMClassifier(**params)
            if is_classification
            else lgb.LGBMRegressor(**params)
        )
        model.fit(X_train, y_train)

        if is_classification:
            preds = model.predict(X_val)
            return accuracy_score(y_val, preds)
        else:
            preds = model.predict(X_val)
            return -(mean_squared_error(y_val, preds) ** 0.5)

    return objective
