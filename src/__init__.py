"""
Credit Card Fraud Detection Package

A comprehensive machine learning solution for detecting fraudulent credit card transactions.
Built following CRISP-DM methodology with production-ready features.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .data_processing import DataProcessor
from .feature_engineering import FeatureEngineer
from .model_training import ModelTrainer
from .evaluation import ModelEvaluator
from .main import FraudDetectionPipeline
from .utils import ConfigManager, setup_logging

__all__ = [
    "DataProcessor",
    "FeatureEngineer", 
    "ModelTrainer",
    "ModelEvaluator",
    "FraudDetectionPipeline",
    "ConfigManager",
    "setup_logging"
]