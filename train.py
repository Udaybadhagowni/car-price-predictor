# 📄 train.py - Updated to handle compatibility
import pandas as pd
import logging
import warnings
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from config import config
from models.pipeline import CarPriceModel

# Suppress warnings
warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_sklearn_version():
    """Check and log sklearn version for compatibility"""
    import sklearn
    logger.info(f"scikit-learn version: {sklearn.__version__}")
    return sklearn.__version__


def main():
    """Main training function with version checks"""
    logger.info("=" * 60)
    logger.info("🚗 CAR PRICE MODEL TRAINING")
    logger.info("=" * 60)

    # Check versions
    sklearn_version = check_sklearn_version()
    logger.info(f"📊 Training with sklearn {sklearn_version}")

    try:
        # Load data
        logger.info(f"📁 Loading data from {config.paths.train_data_path}")
        df = pd.read_csv(config.paths.train_data_path)
        logger.info(f"📈 Data shape: {df.shape}")

        # Check if model exists and warn about compatibility
        import os
        if os.path.exists(config.paths.model_save_path):
            logger.warning("⚠️ Existing model found. It will be overwritten.")
            logger.warning("   If you loaded this model before, retraining will fix compatibility issues.")

            # Backup old model
            backup_path = config.paths.model_save_path + '.backup'
            if os.path.exists(config.paths.model_save_path):
                import shutil
                shutil.copy2(config.paths.model_save_path, backup_path)
                logger.info(f"📦 Old model backed up to {backup_path}")

        # Initialize and train model
        logger.info("🤖 Initializing model...")
        model = CarPriceModel(config)

        logger.info("🎯 Starting training...")
        metrics = model.train(df, optimize=True)

        # Save model
        logger.info("💾 Saving trained model...")
        model.save()

        logger.info("=" * 60)
        logger.info("✅ TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        logger.info(f"📊 Validation RMSE: {metrics['val_rmse']:.2f}")
        logger.info(f"📊 Validation R²: {metrics['val_r2']:.4f}")
        logger.info(f"📊 Test RMSE: {metrics['test_rmse']:.2f}")
        logger.info(f"📊 Test R²: {metrics['test_r2']:.4f}")
        logger.info(f"💾 Model saved to: {config.paths.model_save_path}")
        logger.info("=" * 60)

        # IMPORTANT: Version compatibility note
        logger.info("💡 IMPORTANT: Use this sklearn version for prediction:")
        logger.info(f"   pip install scikit-learn=={sklearn_version}")

    except Exception as e:
        logger.error(f"❌ Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()