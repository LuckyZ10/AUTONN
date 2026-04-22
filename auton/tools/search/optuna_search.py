from pathlib import Path
from typing import Any, Dict, Optional


class _EarlyStoppingCallback:
    def __init__(self, patience: int):
        self.patience = patience
        self._best_score = None
        self._trials_without_improve = 0

    def __call__(self, study, trial):
        score = trial.value
        if self._best_score is None or score > self._best_score:
            self._best_score = score
            self._trials_without_improve = 0
        else:
            self._trials_without_improve += 1
        if self._trials_without_improve >= self.patience:
            study.stop()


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
            X, y, test_size=0.2, random_state=seed,
            stratify=y if task_type == "classification" else None,
        )

        is_classification = task_type == "classification"

        if self.mode == "refine":
            return self._run_refine(
                X_train, y_train, X_val, y_val,
                is_classification, seed, n_trials, patience,
            )

        # Standalone mode
        objective_fn = _make_objective(
            X_train, y_train, X_val, y_val, is_classification, seed
        )

        study = optuna.create_study(
            direction="maximize" if is_classification else "minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        early_stop = _EarlyStoppingCallback(patience)
        study.optimize(objective_fn, n_trials=n_trials, callbacks=[early_stop])

        best_score = study.best_value
        metric_name = "accuracy" if is_classification else "rmse"

        return {
            "mode": "standalone",
            "best_params": study.best_params,
            "best_score": best_score,
            "metric": metric_name,
            "n_trials": len(study.trials),
            "status": "completed",
        }

    def _run_refine(
        self, X_train, y_train, X_val, y_val,
        is_classification, seed, n_trials, patience,
    ):
        import optuna

        # Phase 1: quick baseline to seed params
        baseline_obj = _make_objective(
            X_train, y_train, X_val, y_val, is_classification, seed
        )
        baseline_study = optuna.create_study(
            direction="maximize" if is_classification else "minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        baseline_study.optimize(baseline_obj, n_trials=3)
        baseline_score = baseline_study.best_value
        seed_params = baseline_study.best_params

        # Phase 2: refine around seed params ±50%
        refine_obj = _make_refine_objective(
            X_train, y_train, X_val, y_val, is_classification, seed, seed_params,
        )
        refine_study = optuna.create_study(
            direction="maximize" if is_classification else "minimize",
            sampler=optuna.samplers.TPESampler(seed=seed + 1),
        )
        early_stop = _EarlyStoppingCallback(patience)
        refine_n_trials = n_trials if n_trials > 3 else 100
        refine_study.optimize(refine_obj, n_trials=refine_n_trials, callbacks=[early_stop])

        best_score = refine_study.best_value
        metric_name = "accuracy" if is_classification else "rmse"
        improvement = best_score - baseline_score

        return {
            "mode": "refine",
            "best_params": refine_study.best_params,
            "seed_params": seed_params,
            "best_score": best_score,
            "baseline_score": baseline_score,
            "improvement": improvement,
            "metric": metric_name,
            "n_trials": len(refine_study.trials),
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


def _make_refine_objective(X_train, y_train, X_val, y_val, is_classification, seed, seed_params):
    import lightgbm as lgb
    from sklearn.metrics import accuracy_score, mean_squared_error

    def _clamp(val, low, high):
        return max(low, min(high, val))

    def objective(trial):
        sp = seed_params

        num_leaves_center = sp.get("num_leaves", 100)
        lr_center = sp.get("learning_rate", 0.1)
        n_est_center = sp.get("n_estimators", 500)
        mcs_center = sp.get("min_child_samples", 20)

        num_leaves = trial.suggest_int(
            "num_leaves",
            _clamp(int(num_leaves_center * 0.5), 10, 500),
            _clamp(int(num_leaves_center * 1.5), 10, 500),
        )
        learning_rate = trial.suggest_float(
            "learning_rate",
            max(0.001, lr_center * 0.5),
            min(0.5, lr_center * 1.5),
            log=True,
        )
        n_estimators = trial.suggest_int(
            "n_estimators",
            _clamp(int(n_est_center * 0.5), 50, 3000),
            _clamp(int(n_est_center * 1.5), 50, 3000),
        )
        min_child_samples = trial.suggest_int(
            "min_child_samples",
            _clamp(int(mcs_center * 0.5), 2, 200),
            _clamp(int(mcs_center * 1.5), 2, 200),
        )

        params = {
            "objective": "binary" if is_classification else "regression",
            "metric": "binary_logloss" if is_classification else "rmse",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "min_child_samples": min_child_samples,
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
