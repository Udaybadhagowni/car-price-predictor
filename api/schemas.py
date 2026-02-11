# 📄 api/schemas.py - FastAPI Data Models
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime


class CarInput(BaseModel):
    """Input schema for a single car prediction"""
    brand: str = Field(..., description="Car brand", example="Toyota")
    model_year: int = Field(..., ge=1990, le=2024, description="Model year", example=2020)
    engine: str = Field(..., description="Engine description", example="V6 3.5L")
    horsepower: Optional[float] = Field(None, ge=0, description="Horsepower", example=300)
    transmission: str = Field(..., description="Transmission type", example="Automatic")
    ext_col: str = Field(..., description="Exterior color", example="Black")
    int_col: str = Field(..., description="Interior color", example="Black")
    accident: Optional[str] = Field("None", description="Accident history", example="None")
    clean_title: Optional[str] = Field("Yes", description="Clean title status", example="Yes")
    mileage: Optional[float] = Field(None, ge=0, description="Mileage in miles", example=30000)

    @validator('horsepower')
    def validate_horsepower(cls, v):
        if v is not None and v <= 0:
            raise ValueError("Horsepower must be positive")
        return v

    @validator('mileage')
    def validate_mileage(cls, v):
        if v is not None and v < 0:
            raise ValueError("Mileage cannot be negative")
        return v

    class Config:
        schema_extra = {
            "example": {
                "brand": "Toyota",
                "model_year": 2020,
                "engine": "V6 3.5L",
                "horsepower": 300,
                "transmission": "Automatic",
                "ext_col": "Black",
                "int_col": "Black",
                "accident": "None",
                "clean_title": "Yes",
                "mileage": 30000
            }
        }


class CarResponse(BaseModel):
    """Response schema for a single car prediction"""
    success: bool
    predicted_price: float
    message: str
    car_details: Dict[str, Any]
    model_info: Optional[Dict[str, Any]] = None
    prediction_timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        schema_extra = {
            "example": {
                "success": True,
                "predicted_price": 28500.50,
                "message": "Prediction successful",
                "car_details": {
                    "brand": "Toyota",
                    "model_year": 2020,
                    "engine": "V6 3.5L"
                },
                "prediction_timestamp": "2024-01-15T10:30:00"
            }
        }


class BatchRequest(BaseModel):
    """Request schema for batch prediction"""
    cars: List[CarInput]

    class Config:
        schema_extra = {
            "example": {
                "cars": [
                    {
                        "brand": "Toyota",
                        "model_year": 2020,
                        "engine": "V6 3.5L",
                        "horsepower": 300,
                        "transmission": "Automatic",
                        "ext_col": "Black",
                        "int_col": "Black",
                        "accident": "None",
                        "clean_title": "Yes",
                        "mileage": 30000
                    },
                    {
                        "brand": "Honda",
                        "model_year": 2019,
                        "engine": "I4 2.0L",
                        "horsepower": 200,
                        "transmission": "CVT",
                        "ext_col": "White",
                        "int_col": "Beige",
                        "accident": "At least 1",
                        "clean_title": "Yes",
                        "mileage": 45000
                    }
                ]
            }
        }


class BatchResponse(BaseModel):
    """Response schema for batch prediction"""
    success: bool
    total_cars: int
    predictions: List[Dict[str, Any]]
    message: str
    processing_time_ms: Optional[float] = None

    class Config:
        schema_extra = {
            "example": {
                "success": True,
                "total_cars": 2,
                "predictions": [
                    {
                        "car_id": 0,
                        "predicted_price": 28500.50,
                        "success": True
                    },
                    {
                        "car_id": 1,
                        "predicted_price": 22500.75,
                        "success": True
                    }
                ],
                "message": "Successfully predicted prices for 2 cars"
            }
        }


class ModelInfo(BaseModel):
    """Schema for model information"""
    model_type: str
    num_features: int
    is_trained: bool
    training_date: Optional[str]
    accuracy: Optional[float]
    version: str = "1.0.0"

    class Config:
        schema_extra = {
            "example": {
                "model_type": "xgboost",
                "num_features": 15,
                "is_trained": True,
                "training_date": "2024-01-10",
                "accuracy": 0.95,
                "version": "1.0.0"
            }
        }