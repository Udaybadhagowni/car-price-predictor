# 📄 api/main.py - FastAPI Backend Server
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.pipeline import CarPriceModel
from api.schemas import CarInput, CarResponse, BatchRequest, BatchResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Car Price Prediction API",
    description="REST API for predicting car prices using ML model",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
_model = None


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global _model
    try:
        _model = CarPriceModel.load()
        logger.info("✅ Model loaded successfully")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {str(e)}")
        raise


@app.get("/")
async def root():
    """Root endpoint - API information"""
    return {
        "service": "Car Price Prediction API",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "batch_predict": "/predict/batch",
            "model_info": "/model/info",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "status": "healthy",
        "model_loaded": True,
        "service": "Car Price Prediction API"
    }


@app.get("/model/info")
async def model_info():
    """Get model information"""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        info = _model.get_model_info()
        return {
            "status": "success",
            "model_info": info
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict", response_model=CarResponse)
async def predict_single(car: CarInput):
    """Predict price for a single car"""
    try:
        # Convert input to DataFrame
        car_dict = car.dict()
        input_df = pd.DataFrame([car_dict])

        # Make prediction
        prediction = _model.predict(input_df)[0]

        # Get model confidence (example)
        model_info = _model.get_model_info()

        return CarResponse(
            success=True,
            predicted_price=float(prediction),
            message="Prediction successful",
            car_details=car_dict,
            model_info={
                "model_type": model_info.get('model_type'),
                "training_date": model_info.get('training_date'),
                "confidence": "high"  # You can add actual confidence calculation
            }
        )

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(batch_request: BatchRequest):
    """Predict prices for multiple cars"""
    try:
        # Convert list of cars to DataFrame
        cars_data = [car.dict() for car in batch_request.cars]
        input_df = pd.DataFrame(cars_data)

        # Make predictions
        predictions = _model.predict(input_df)

        # Prepare response
        results = []
        for i, (car_data, pred) in enumerate(zip(cars_data, predictions)):
            results.append({
                "car_id": i,
                "car_details": car_data,
                "predicted_price": float(pred),
                "success": True
            })

        return BatchResponse(
            success=True,
            total_cars=len(results),
            predictions=results,
            message=f"Successfully predicted prices for {len(results)} cars"
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/from_csv")
async def predict_from_csv(file_content: str):
    """Predict from CSV string"""
    try:
        # Parse CSV string
        from io import StringIO
        df = pd.read_csv(StringIO(file_content))

        # Make predictions
        predictions = _model.predict(df)
        df['predicted_price'] = predictions

        # Convert back to CSV
        result_csv = df.to_csv(index=False)

        return JSONResponse(
            content={
                "success": True,
                "message": f"Predicted {len(df)} cars",
                "result_csv": result_csv
            }
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": exc.detail}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled error: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": "Internal server error"}
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)