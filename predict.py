# 📄 predict.py - Enhanced with API options
import pandas as pd
import numpy as np
import json
import requests
import sys
from pathlib import Path
import logging

sys.path.append(str(Path(__file__).parent))

from config import config
from models.pipeline import CarPriceModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CarPricePredictor:
    """Main predictor class with multiple interfaces"""

    def __init__(self):
        self.model = None

    def load_model(self):
        """Load the trained model"""
        self.model = CarPriceModel.load()
        logger.info("Model loaded successfully")

    def predict_single(self, car_data: dict) -> float:
        """Predict price for a single car"""
        if self.model is None:
            self.load_model()

        df = pd.DataFrame([car_data])
        prediction = self.model.predict(df)[0]
        return float(prediction)

    def predict_batch(self, cars_data: list) -> list:
        """Predict prices for multiple cars"""
        if self.model is None:
            self.load_model()

        df = pd.DataFrame(cars_data)
        predictions = self.model.predict(df)
        return predictions.tolist()

    def predict_from_csv(self, csv_path: str) -> pd.DataFrame:
        """Predict from CSV file"""
        if self.model is None:
            self.load_model()

        df = pd.read_csv(csv_path)
        predictions = self.model.predict(df)
        df['predicted_price'] = predictions
        return df

    def predict_via_api(self, car_data: dict, api_url: str = "http://localhost:8000") -> dict:
        """Predict using FastAPI endpoint"""
        try:
            response = requests.post(
                f"{api_url}/predict",
                json=car_data,
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {str(e)}")
            raise

    def batch_predict_via_api(self, cars_data: list, api_url: str = "http://localhost:8000") -> dict:
        """Batch predict using FastAPI endpoint"""
        try:
            response = requests.post(
                f"{api_url}/predict/batch",
                json={"cars": cars_data},
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {str(e)}")
            raise


def main():
    """Example usage with multiple interfaces"""
    predictor = CarPricePredictor()

    # Example car data
    example_car = {
        'brand': 'Toyota',
        'model_year': 2020,
        'engine': 'V6 3.5L',
        'horsepower': 300,
        'transmission': 'Automatic',
        'ext_col': 'Black',
        'int_col': 'Black',
        'accident': 'None',
        'clean_title': 'Yes',
        'mileage': 30000
    }

    print("=" * 60)
    print("🚗 CAR PRICE PREDICTOR - MULTIPLE INTERFACES")
    print("=" * 60)

    # Option 1: Direct model prediction
    print("\n1. 📊 Direct Model Prediction:")
    print("-" * 40)
    price = predictor.predict_single(example_car)
    print(f"   Predicted Price: ${price:,.2f}")

    # Option 2: Batch prediction
    print("\n2. 📈 Batch Prediction Example:")
    print("-" * 40)
    batch_cars = [
        example_car,
        {
            'brand': 'Honda',
            'model_year': 2019,
            'engine': 'I4 2.0L',
            'horsepower': 200,
            'transmission': 'CVT',
            'ext_col': 'White',
            'int_col': 'Beige',
            'accident': 'At least 1',
            'clean_title': 'Yes',
            'mileage': 45000
        }
    ]

    batch_prices = predictor.predict_batch(batch_cars)
    for i, price in enumerate(batch_prices):
        print(f"   Car {i + 1}: ${price:,.2f}")

    # Option 3: API prediction (if API is running)
    print("\n3. 🌐 API Prediction (if server is running):")
    print("-" * 40)
    print("   Start API server: uvicorn api.main:app --reload")
    print("   Then uncomment the code below to test API")

    """
    # Uncomment when API is running
    try:
        api_result = predictor.predict_via_api(example_car)
        print(f"   API Response: {api_result['predicted_price']}")
    except:
        print("   ❌ API server not running")
    """

    # Option 4: Streamlit UI instructions
    print("\n4. 🎨 Streamlit Web Interface:")
    print("-" * 40)
    print("   Run: streamlit run webapp/app.py")
    print("   Open: http://localhost:8501")

    print("\n" + "=" * 60)
    print("✅ Prediction methods ready!")
    print("=" * 60)


if __name__ == "__main__":
    main()