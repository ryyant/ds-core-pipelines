import logging
import pandas as pd
from sklearn import datasets

logger = logging.getLogger(__name__)


class DataExtractor:
    """Loads data from sklearn built-in datasets or CSV files."""

    SKLEARN_LOADERS = {
        "breast_cancer": datasets.load_breast_cancer,
        "iris": datasets.load_iris,
        "wine": datasets.load_wine,
        "digits": datasets.load_digits,
    }

    def __init__(self, config: dict):
        self.source = config["source"]
        self.dataset_name = config.get("dataset_name", "")
        self.csv_path = config.get("csv_path", "")
        self.target_column = config.get("target_column", "")

    def extract(self) -> pd.DataFrame:
        if self.source == "sklearn":
            return self._load_sklearn()
        elif self.source == "csv":
            return self._load_csv()
        else:
            raise ValueError(f"Unknown data source: {self.source}")

    def _load_sklearn(self) -> pd.DataFrame:
        loader = self.SKLEARN_LOADERS.get(self.dataset_name)
        if loader is None:
            raise ValueError(
                f"Unknown sklearn dataset: {self.dataset_name}. "
                f"Available: {list(self.SKLEARN_LOADERS.keys())}"
            )

        data = loader()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df["target"] = data.target
        logger.info("Loaded sklearn '%s': %d samples, %d features",
                     self.dataset_name, df.shape[0], df.shape[1] - 1)
        return df

    def _load_csv(self) -> pd.DataFrame:
        if not self.csv_path:
            raise ValueError("csv_path must be specified when source is 'csv'")
        df = pd.read_csv(self.csv_path)
        logger.info("Loaded CSV '%s': %d samples, %d columns",
                     self.csv_path, df.shape[0], df.shape[1])
        return df
