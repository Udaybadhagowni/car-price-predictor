# cleanup_models.py
import os
import glob
import shutil


def cleanup_models():
    """Completely clean the models directory"""
    print("🧹 CLEANING UP MODEL FILES...")

    # Create backup
    if os.path.exists("models"):
        if os.path.exists("models_backup"):
            shutil.rmtree("models_backup")
        shutil.copytree("models", "models_backup")
        print("📦 Old models backed up to models_backup/")

    # Remove all model files
    patterns = ["models/*.pkl", "models/*.joblib", "models/*.json"]

    for pattern in patterns:
        for file_path in glob.glob(pattern):
            try:
                os.remove(file_path)
                print(f"🗑️  Removed: {file_path}")
            except:
                pass

    # Create fresh directory
    if not os.path.exists("models"):
        os.makedirs("models")

    print("✅ Models directory cleaned!")
    print("\n📢 NEXT STEPS:")
    print("1. Run: python train.py")
    print("2. Run: python predict.py")


if __name__ == "__main__":
    cleanup_models()