import logging
from typing import List

from .data_extractor import DataExtractor
from .data_processor import DataProcessor
from .data_validator import DataValidator
from .eda_analyzer import EDAAnalyzer
from .model_evaluator import ModelEvaluator
from .model_store import ModelStore
from .model_trainer import ModelTrainer
from .visualizer import Visualizer

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the full ML pipeline from extraction to evaluation."""

    def __init__(self, config: dict):
        self.config = config
        self.extractor = DataExtractor(config["data"])
        self.processor = DataProcessor(config)
        self.evaluator = ModelEvaluator()
        self.store = ModelStore(config.get("output", {}).get("model_dir", "models"))
        self.visualizer = Visualizer(config.get("output", {}).get("plot_dir", "plots"))

        self.validator = DataValidator(config)

        target = config["data"].get("target_column", "") or "target"
        self.eda = EDAAnalyzer(target_column=target)
        self.run_eda = config.get("eda", {}).get("enabled", True)

    def run(self) -> List[dict]:
        compare = self.config["model"].get("compare_all", False)
        tune = self.config["model"].get("tune", False)
        cv_folds = self.config["model"].get("cv_folds", 5)

        # --- Extract ---
        logger.info("Extracting data...")
        df = self.extractor.extract()

        # --- Validate ---
        logger.info("Validating data...")
        df = self.validator.validate(df)

        # --- EDA ---
        if self.run_eda:
            logger.info("Running EDA...")
            eda_report = self.eda.analyze(df)
            self.visualizer.plot_eda(eda_report)

        # --- Process ---
        logger.info("Processing data...")
        X_train, X_test, y_train, y_test = self.processor.process(df)
        feature_names = self.processor.feature_names

        # --- Train & Evaluate ---
        algorithms = list(ModelTrainer.ALGORITHMS.keys()) if compare else [self.config["model"]["algorithm"]]

        all_results = []
        model_data = []
        best_score = -1.0
        best_algorithm = None
        best_trainer = None

        for algorithm in algorithms:
            logger.info("Training %s...", algorithm)
            params = self.config["model"]["params"].get(algorithm, {})
            trainer = ModelTrainer(algorithm, params, cv_folds)

            if tune:
                trainer.tune(X_train, y_train)
            else:
                trainer.train(X_train, y_train)

            trainer.cross_validate(X_train, y_train)

            y_train_pred = trainer.predict(X_train)
            y_test_pred = trainer.predict(X_test)
            y_train_proba = trainer.predict_proba(X_train)
            y_test_proba = trainer.predict_proba(X_test)

            metrics = self.evaluator.evaluate(
                y_train, y_train_pred, y_test, y_test_pred,
                y_train_proba, y_test_proba,
            )
            self.evaluator.log_report(algorithm, trainer.cv_scores, trainer.oob_score)

            all_results.append({"algorithm": algorithm, **metrics})
            model_data.append({
                "algorithm": algorithm,
                "model": trainer.model,
                "y_test": y_test,
                "y_pred": y_test_pred,
                "X_test": X_test,
            })

            score = metrics.get("auc", metrics["f1"])
            if score > best_score:
                best_score = score
                best_algorithm = algorithm
                best_trainer = trainer

        # --- Plots ---
        self.visualizer.plot_evaluation_grid(model_data)
        self.visualizer.plot_feature_importance(model_data, feature_names)
        if compare:
            self.evaluator.log_leaderboard(all_results)
            self.visualizer.plot_model_comparison(all_results)

        # --- Save best model ---
        self.store.save(best_trainer.model, best_algorithm)
        logger.info("Best model: %s (AUC: %.4f) — saved to models/", best_algorithm, best_score)

        return all_results
