# 📄 config.py - COMPLETE WITH LOAD METHOD
import json
from dataclasses import dataclass, asdict
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    model_type: str = "xgboost"
    random_state: int = 42
    test_size: float = 0.2
    val_size: float = 0.2


@dataclass
class FeatureConfig:
    target_column: str = "price"
    id_column: str = "id"
    current_year: int = 2025
    luxury_brands: List[str] = None
    desirable_ext_colors: List[str] = None
    desirable_int_colors: List[str] = None
    high_missing_threshold: float = 10.0

    def __post_init__(self):
        if self.luxury_brands is None:
            self.luxury_brands = ['Genesis', 'Mercedes-Benz', 'Lincoln']
        if self.desirable_ext_colors is None:
            self.desirable_ext_colors = ['Black', 'Silver', 'White']
        if self.desirable_int_colors is None:
            self.desirable_int_colors = ['Black', 'Beige']


@dataclass
class PreprocessingConfig:
    numerical_imputer_strategy: str = "mean"
    categorical_imputer_strategy: str = "most_frequent"
    knn_neighbors: int = 15
    high_cardinality_threshold: int = 10
    use_target_encoding: bool = True
    outlier_contamination: float = 0.1


@dataclass
class PathConfig:
    train_data_path: str = "data/train.csv"
    test_data_path: str = "data/test.csv"
    model_save_path: str = "models/car_price_model.pkl"
    preprocessor_save_path: str = "models/preprocessor.pkl"
    config_save_path: str = "models/config.json"
    feature_names_path: str = "models/car_price_model_features.json"


class Config:
    """Main configuration class"""

    def __init__(self):
        self.model = ModelConfig()
        self.features = FeatureConfig()
        self.preprocessing = PreprocessingConfig()
        self.paths = PathConfig()

    def to_dict(self):
        """Convert configuration to dictionary"""
        return {
            'model': asdict(self.model),
            'features': asdict(self.features),
            'preprocessing': asdict(self.preprocessing),
            'paths': asdict(self.paths)
        }

    def save(self, path: str):
        """Save configuration to JSON file"""
        try:
            config_dict = self.to_dict()
            with open(path, 'w') as f:
                json.dump(config_dict, f, indent=2)
            logger.info(f"Configuration saved to {path}")
        except Exception as e:
            logger.error(f"Failed to save configuration: {str(e)}")
            raise

    @classmethod
    def load(cls, path: str):
        """Load configuration from JSON file"""
        try:
            with open(path, 'r') as f:
                config_dict = json.load(f)

            # Create Config instance
            config = cls()

            # Update model config
            config.model = ModelConfig(**config_dict['model'])

            # Update features config
            config.features = FeatureConfig(**config_dict['features'])

            # Update preprocessing config
            config.preprocessing = PreprocessingConfig(**config_dict['preprocessing'])

            # Update paths config
            config.paths = PathConfig(**config_dict['paths'])

            logger.info(f"Configuration loaded from {path}")
            return config

        except FileNotFoundError:
            logger.error(f"Configuration file not found: {path}")
            raise
        except json.JSONDecodeError:
            logger.error(f"Invalid JSON in configuration file: {path}")
            raise
        except Exception as e:
            logger.error(f"Failed to load configuration: {str(e)}")
            raise


# Global configuration instance
config = Config()