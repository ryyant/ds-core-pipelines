import logging
import os
import joblib

logger = logging.getLogger(__name__)


class ModelStore:
    """Saves and loads trained models using joblib."""

    def __init__(self, directory: str = "models"):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)

    def save(self, model, name: str) -> str:
        path = os.path.join(self.directory, f"{name}.joblib")
        joblib.dump(model, path)
        logger.info("Saved model to %s", path)
        return path

    def load(self, name: str):
        path = os.path.join(self.directory, f"{name}.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model at {path}")
        model = joblib.load(path)
        logger.info("Loaded model from %s", path)
        return model
