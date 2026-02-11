# 📄 api/endpoints.py - WEB API
from fastapi import FastAPI, HTTPException
import pandas as pd
import logging
from api.schemas import CarInput, PredictionResponse
from models.pipeline import CarPriceModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Car Price Prediction API")

_model = None


@app.on_event("startup")
async def startup_event():
    global _model
    try:
        _model = CarPriceModel.load()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise


@app.get("/")
async def root():
    return {"status": "healthy", "service": "Car Price Prediction API"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(car: CarInput):
    try:
        # Convert input to dict
        input_dict = car.dict()

        # Convert to DataFrame
        df = pd.DataFrame([input_dict])

        # Make prediction
        prediction = _model.predict(df)[0]

        return PredictionResponse(
            predicted_price=float(prediction),
            confidence_score=None,
            is_outlier=None,
            processing_time_ms=0.0
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))