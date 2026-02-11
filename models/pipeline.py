# 📄 models/pipeline.py - COMPLETE WITH ALL METHODS
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import pickle
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import optuna
import logging
from datetime import datetime
import warnings

# Suppress sklearn compatibility warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

from preprocessing.feature_engineering import FeatureEngineer
from preprocessing.transformers import PreprocessingPipeline

logger = logging.getLogger(__name__)


class CarPriceModel:
    def __init__(self, config):
        self.config = config
        self.feature_engineer = FeatureEngineer(config)
        self.preprocessor = PreprocessingPipeline(config)
        self.model = None
        self.feature_names_ = None
        self.best_params_ = None
        self.training_metrics_ = None
        self.training_date_ = None

    def prepare_data(self, df):
        """Prepare data for training"""
        # Apply feature engineering
        df_engineered = self.feature_engineer.transform(df)

        # Separate features and target
        X = df_engineered.drop(columns=[self.config.features.target_column])
        y = df_engineered[self.config.features.target_column]

        # Store feature names for later use
        self.feature_names_ = X.columns.tolist()

        logger.info(f"Prepared data: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y

    def train_test_split(self, X, y):
        """Split data into train, validation, and test sets"""
        # First split: separate test set
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y,
            test_size=self.config.model.test_size,
            random_state=self.config.model.random_state
        )

        # Second split: separate validation from train
        val_ratio = self.config.model.val_size / (1 - self.config.model.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=val_ratio,
            random_state=self.config.model.random_state
        )

        logger.info(f"Data splits - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    def optimize_hyperparameters(self, X_train, y_train, X_val, y_val, n_trials=50):
        """Optimize hyperparameters using Optuna"""

        def objective(trial):
            params = {
                'objective': 'reg:squarederror',
                'eval_metric': 'rmse',
                'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                'random_state': self.config.model.random_state
            }

            model = xgb.XGBRegressor(**params)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))

            return rmse

        logger.info("Starting hyperparameter optimization...")
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)

        self.best_params_ = study.best_params
        logger.info(f"Best hyperparameters: {self.best_params_}")
        logger.info(f"Best RMSE: {study.best_value:.4f}")

        return study.best_params

    # ========== MAIN TRAIN METHOD (THIS WAS MISSING!) ==========
    def train(self, df, optimize=True):
        """Train the complete pipeline"""
        logger.info("Starting model training...")
        self.training_date_ = datetime.now().isoformat()

        # 1. Prepare data
        X, y = self.prepare_data(df)

        # 2. Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.train_test_split(X, y)

        # 3. Fit preprocessing pipeline
        logger.info("Fitting preprocessing pipeline...")
        self.preprocessor.fit(X_train, y_train)

        # 4. Transform data (remove outliers from training data)
        X_train_processed, y_train_processed = self.preprocessor.transform(
            X_train, y_train, remove_outliers=True
        )
        X_val_processed = self.preprocessor.transform(
            X_val, remove_outliers=False
        )

        logger.info(f"After preprocessing - Train: {X_train_processed.shape}")

        # 5. Train model
        if optimize:
            logger.info("Optimizing hyperparameters...")
            best_params = self.optimize_hyperparameters(
                X_train_processed, y_train_processed,
                X_val_processed, y_val,
                n_trials=50
            )

            # Train final model with best parameters
            self.model = xgb.XGBRegressor(**best_params, random_state=self.config.model.random_state)
        else:
            # Train with default parameters
            self.model = xgb.XGBRegressor(random_state=self.config.model.random_state)

        logger.info("Training final model...")
        self.model.fit(X_train_processed, y_train_processed)

        # 6. Evaluate
        y_val_pred = self.model.predict(X_val_processed)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        val_r2 = r2_score(y_val, y_val_pred)

        logger.info(f"Validation RMSE: {val_rmse:.4f}")
        logger.info(f"Validation R²: {val_r2:.4f}")

        # Transform and evaluate on test set
        X_test_processed = self.preprocessor.transform(X_test, remove_outliers=False)
        y_test_pred = self.model.predict(X_test_processed)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_r2 = r2_score(y_test, y_test_pred)

        logger.info(f"Test RMSE: {test_rmse:.4f}")
        logger.info(f"Test R²: {test_r2:.4f}")

        # Store metrics
        self.training_metrics_ = {
            'val_rmse': float(val_rmse),
            'val_r2': float(val_r2),
            'test_rmse': float(test_rmse),
            'test_r2': float(test_r2),
            'best_params': self.best_params_,
            'training_date': self.training_date_,
            'num_features': len(self.feature_names_),
            'train_samples': len(X_train_processed),
            'test_samples': len(X_test_processed)
        }

        return self.training_metrics_

    def predict(self, df):
        """Make predictions on new data"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")

        if self.feature_names_ is None:
            raise ValueError("Feature names not available. Model may not be properly loaded.")

        # 1. Apply feature engineering
        df_engineered = self.feature_engineer.transform(df)

        # 2. Get features (excluding target if present)
        if self.config.features.target_column in df_engineered.columns:
            X = df_engineered.drop(columns=[self.config.features.target_column])
        else:
            X = df_engineered

        # 3. Ensure all expected features are present
        missing_features = set(self.feature_names_) - set(X.columns)
        if missing_features:
            logger.warning(f"Missing features: {missing_features}. Adding with NaN.")
            for feature in missing_features:
                X[feature] = np.nan

        # 4. Reorder columns to match training order
        X = X[self.feature_names_]

        # 5. Preprocess
        X_processed = self.preprocessor.transform(X, remove_outliers=False)

        # 6. Make predictions
        predictions = self.model.predict(X_processed)

        return predictions

    def _get_dependency_versions(self):
        """Get versions of key dependencies for compatibility"""
        import sys
        import sklearn

        versions = {
            'python': sys.version.split()[0],
            'sklearn': sklearn.__version__,
            'xgboost': xgb.__version__ if 'xgb' in globals() else 'N/A',
            'pandas': pd.__version__,
            'numpy': np.__version__
        }
        return versions

    def _validate_before_save(self):
        """Validate that model is ready to save"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        if self.preprocessor is None:
            raise ValueError("Preprocessor not initialized.")
        if self.feature_names_ is None:
            raise ValueError("Feature names not available.")

        logger.debug("✓ Model validation passed")

    def save(self, model_path=None, preprocessor_path=None, config_path=None):
        """Save model pipeline with compatibility info"""
        try:
            # Set default paths
            if model_path is None:
                model_path = self.config.paths.model_save_path
            if config_path is None:
                config_path = self.config.paths.config_save_path

            # Create directories
            os.makedirs(os.path.dirname(model_path), exist_ok=True)

            # Validate
            self._validate_before_save()

            logger.info("💾 Saving model pipeline with compatibility info...")

            # Get dependency versions
            versions = self._get_dependency_versions()

            # Save complete pipeline with joblib
            pipeline_data = {
                'model': self.model,
                'preprocessor': self.preprocessor,
                'feature_names': self.feature_names_,
                'training_metrics': self.training_metrics_,
                'training_date': self.training_date_,
                'best_params': self.best_params_,
                'versions': versions,
                'model_type': 'xgboost' if isinstance(self.model, xgb.XGBRegressor) else 'unknown'
            }

            # Save with joblib (recommended for sklearn)
            joblib.dump(pipeline_data, model_path, compress=3)
            logger.info(f"✓ Complete pipeline saved to {model_path}")

            # Also save feature names separately as JSON
            feature_info = {
                'feature_names': self.feature_names_,
                'target_column': self.config.features.target_column,
                'saved_date': datetime.now().isoformat(),
                'num_samples': len(self.feature_names_) if self.feature_names_ else 0
            }

            feature_path = model_path.replace('.pkl', '_features.json')
            with open(feature_path, 'w', encoding='utf-8') as f:
                json.dump(feature_info, f, indent=2)

            logger.info(f"✓ Feature info saved to {feature_path}")

            # Save config
            self.config.save(config_path)

            logger.info("✅ Model pipeline saved with compatibility tracking!")

        except Exception as e:
            logger.error(f"❌ Failed to save model: {str(e)}")
            raise

    @classmethod
    @classmethod
    def load(cls, model_path=None, config_path=None):
        """Load model with better path handling"""
        import os
        from pathlib import Path

        # Get project root (where this file is located)
        CURRENT_DIR = Path(__file__).parent
        PROJECT_ROOT = CURRENT_DIR.parent

        logger.info(f"🔍 Project root: {PROJECT_ROOT}")
        logger.info(f"🔍 Current working directory: {Path.cwd()}")

        # Set absolute paths
        if config_path is None:
            config_path = PROJECT_ROOT / "models" / "config.json"

        if model_path is None:
            model_path = PROJECT_ROOT / "models" / "car_price_model.pkl"

        logger.info(f"🔍 Looking for config at: {config_path}")
        logger.info(f"🔍 Looking for model at: {model_path}")

        # Check if files exist
        if not config_path.exists():
            logger.error(f"❌ Config file not found: {config_path}")
            logger.error("💡 Please train the model first: python train.py")
            raise FileNotFoundError(f"Config file not found: {config_path}")

        if not model_path.exists():
            logger.error(f"❌ Model file not found: {model_path}")
            logger.error("💡 Please train the model first: python train.py")
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Import here to avoid circular imports
        from config import Config

        # Load config
        config = Config.load(str(config_path))
        logger.info("✓ Configuration loaded")

        # Create instance
        instance = cls(config)

        # Load model
        import joblib
        try:
            pipeline_data = joblib.load(str(model_path))
            logger.info("✓ Model loaded with joblib")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {str(e)}")
            raise

        # Extract data
        instance.model = pipeline_data.get('model')
        instance.preprocessor = pipeline_data.get('preprocessor')
        instance.feature_names_ = pipeline_data.get('feature_names')
        instance.best_params_ = pipeline_data.get('best_params')
        instance.training_metrics_ = pipeline_data.get('training_metrics')
        instance.training_date_ = pipeline_data.get('training_date')

        logger.info("✅ Model loaded successfully!")
        logger.info(f"  Features: {len(instance.feature_names_) if instance.feature_names_ else 0}")

        return instance

    def _validate_loaded_model(self):
        """Basic validation of loaded model"""
        if self.model is None:
            raise ValueError("Model not loaded")

        if self.feature_names_ is None or len(self.feature_names_) == 0:
            logger.warning("Feature names not loaded. Prediction may fail.")

        logger.debug("✓ Loaded model validation passed")

    def get_model_info(self):
        """Get information about the trained model"""
        return {
            'model_type': self.config.model.model_type,
            'num_features': len(self.feature_names_) if self.feature_names_ else 0,
            'is_trained': self.model is not None,
            'training_date': self.training_date_,
            'best_params': self.best_params_,
            'metrics': self.training_metrics_
        }