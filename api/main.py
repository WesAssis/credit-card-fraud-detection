"""
FastAPI application for fraud detection model serving.

Provides REST API endpoints for model prediction and health checks.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import logging

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import setup_logging, load_config

# Setup logging
logger = setup_logging("logs/api.log")

# Load configuration
try:
    config = load_config("config/config.yaml")
except Exception as e:
    logger.error(f"Failed to load config: {e}")
    config = {}

# Initialize FastAPI app
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Machine Learning API for detecting credit card fraud",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
MODEL = None
MODEL_METADATA = {}


class TransactionData(BaseModel):
    """Transaction data model for API input."""
    Time: float = Field(..., description="Time elapsed since first transaction")
    Amount: float = Field(..., ge=0, description="Transaction amount")
    V1: float = Field(..., description="PCA component 1")
    V2: float = Field(..., description="PCA component 2")
    V3: float = Field(..., description="PCA component 3")
    V4: float = Field(..., description="PCA component 4")
    V5: float = Field(..., description="PCA component 5")
    V6: float = Field(..., description="PCA component 6")
    V7: float = Field(..., description="PCA component 7")
    V8: float = Field(..., description="PCA component 8")
    V9: float = Field(..., description="PCA component 9")
    V10: float = Field(..., description="PCA component 10")
    V11: float = Field(..., description="PCA component 11")
    V12: float = Field(..., description="PCA component 12")
    V13: float = Field(..., description="PCA component 13")
    V14: float = Field(..., description="PCA component 14")
    V15: float = Field(..., description="PCA component 15")
    V16: float = Field(..., description="PCA component 16")
    V17: float = Field(..., description="PCA component 17")
    V18: float = Field(..., description="PCA component 18")
    V19: float = Field(..., description="PCA component 19")
    V20: float = Field(..., description="PCA component 20")
    V21: float = Field(..., description="PCA component 21")
    V22: float = Field(..., description="PCA component 22")
    V23: float = Field(..., description="PCA component 23")
    V24: float = Field(..., description="PCA component 24")
    V25: float = Field(..., description="PCA component 25")
    V26: float = Field(..., description="PCA component 26")
    V27: float = Field(..., description="PCA component 27")
    V28: float = Field(..., description="PCA component 28")


class BatchTransactionData(BaseModel):
    """Batch transaction data model for API input."""
    transactions: List[TransactionData] = Field(..., description="List of transactions")


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    prediction: int = Field(..., description="Fraud prediction (0: legitimate, 1: fraud)")
    probability: float = Field(..., description="Fraud probability")
    risk_level: str = Field(..., description="Risk level (low, medium, high)")
    timestamp: str = Field(..., description="Prediction timestamp")


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_transactions: int = Field(..., description="Total number of transactions")
    fraud_count: int = Field(..., description="Number of predicted frauds")


class ModelStatus(BaseModel):
    """Model status information."""
    loaded: bool = Field(..., description="Whether model is loaded")
    model_path: Optional[str] = Field(None, description="Path to loaded model")
    model_type: Optional[str] = Field(None, description="Type of loaded model")
    load_time: Optional[str] = Field(None, description="When model was loaded")


def load_model(model_path: Optional[str] = None) -> bool:
    """
    Load the trained model.
    
    Args:
        model_path (Optional[str]): Path to model file
        
    Returns:
        bool: True if model loaded successfully
    """
    global MODEL, MODEL_METADATA
    
    if model_path is None:
        # Try to find best model in models directory
        models_dir = "models"
        if os.path.exists(models_dir):
            model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]
            if model_files:
                # Look for best model file
                best_model_files = [f for f in model_files if 'best_model' in f]
                if best_model_files:
                    model_path = os.path.join(models_dir, best_model_files[0])
                else:
                    model_path = os.path.join(models_dir, model_files[0])
    
    if model_path is None or not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        return False
    
    try:
        MODEL = joblib.load(model_path)
        MODEL_METADATA = {
            "model_path": model_path,
            "load_time": datetime.now().isoformat(),
            "model_type": type(MODEL).__name__
        }
        logger.info(f"Model loaded successfully from {model_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False


def get_risk_level(probability: float) -> str:
    """
    Determine risk level based on fraud probability.
    
    Args:
        probability (float): Fraud probability
        
    Returns:
        str: Risk level
    """
    if probability < 0.3:
        return "low"
    elif probability < 0.7:
        return "medium"
    else:
        return "high"


async def get_model():
    """Dependency to ensure model is loaded."""
    if MODEL is None:
        if not load_model():
            raise HTTPException(
                status_code=503, 
                detail="Model not available. Please load a model first."
            )
    return MODEL


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    logger.info("Starting fraud detection API")
    
    # Try to load model automatically
    load_model()
    
    logger.info("API startup completed")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Credit Card Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": MODEL is not None
    }


@app.get("/model/status", response_model=ModelStatus)
async def model_status():
    """Get current model status."""
    return ModelStatus(
        loaded=MODEL is not None,
        model_path=MODEL_METADATA.get("model_path"),
        model_type=MODEL_METADATA.get("model_type"),
        load_time=MODEL_METADATA.get("load_time")
    )


@app.post("/model/load")
async def load_model_endpoint(model_path: str):
    """Load a specific model."""
    if load_model(model_path):
        return {
            "message": "Model loaded successfully",
            "model_path": model_path,
            "model_type": MODEL_METADATA.get("model_type")
        }
    else:
        raise HTTPException(status_code=400, detail="Failed to load model")


@app.post("/predict", response_model=PredictionResponse)
async def predict_transaction(
    transaction: TransactionData,
    model = Depends(get_model)
):
    """
    Predict fraud for a single transaction.
    
    Args:
        transaction (TransactionData): Transaction data
        model: Loaded ML model
        
    Returns:
        PredictionResponse: Prediction results
    """
    try:
        # Convert to DataFrame
        data_dict = transaction.dict()
        df = pd.DataFrame([data_dict])
        
        # Make prediction
        prediction = int(model.predict(df)[0])
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            probability = float(model.predict_proba(df)[0][1])
        else:
            # Use decision function for models without predict_proba
            decision_score = model.decision_function(df)[0]
            probability = float(1 / (1 + np.exp(-decision_score)))
        
        # Determine risk level
        risk_level = get_risk_level(probability)
        
        logger.info(f"Prediction made: {prediction}, probability: {probability:.4f}")
        
        return PredictionResponse(
            prediction=prediction,
            probability=probability,
            risk_level=risk_level,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    batch_data: BatchTransactionData,
    model = Depends(get_model)
):
    """
    Predict fraud for multiple transactions.
    
    Args:
        batch_data (BatchTransactionData): Batch of transaction data
        model: Loaded ML model
        
    Returns:
        BatchPredictionResponse: Batch prediction results
    """
    try:
        predictions = []
        fraud_count = 0
        
        for transaction in batch_data.transactions:
            # Convert to DataFrame
            data_dict = transaction.dict()
            df = pd.DataFrame([data_dict])
            
            # Make prediction
            prediction = int(model.predict(df)[0])
            
            # Get probability if available
            if hasattr(model, 'predict_proba'):
                probability = float(model.predict_proba(df)[0][1])
            else:
                decision_score = model.decision_function(df)[0]
                probability = float(1 / (1 + np.exp(-decision_score)))
            
            # Determine risk level
            risk_level = get_risk_level(probability)
            
            predictions.append(PredictionResponse(
                prediction=prediction,
                probability=probability,
                risk_level=risk_level,
                timestamp=datetime.now().isoformat()
            ))
            
            if prediction == 1:
                fraud_count += 1
        
        logger.info(f"Batch prediction completed: {len(predictions)} transactions, {fraud_count} frauds")
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_transactions=len(predictions),
            fraud_count=fraud_count
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/model/info")
async def model_info(model = Depends(get_model)):
    """Get information about the loaded model."""
    model_info = {
        "model_type": type(model).__name__,
        "model_parameters": {},
        "feature_count": None
    }
    
    # Get model parameters if available
    if hasattr(model, 'get_params'):
        model_info["model_parameters"] = model.get_params()
    
    # Get feature count if available
    if hasattr(model, 'n_features_in_'):
        model_info["feature_count"] = model.n_features_in_
    
    return model_info


if __name__ == "__main__":
    import uvicorn
    
    # Get configuration from environment or use defaults
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    
    uvicorn.run(app, host=host, port=port)