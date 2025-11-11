"""
Utilities Module

Common utility functions for the credit card fraud detection project.
"""

import os
import yaml
import json
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Union
from datetime import datetime


def setup_logging(log_file: str = "logs/fraud_detection.log", 
                 level: str = "INFO") -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_file (str): Path to log file
        level (str): Logging level
        
    Returns:
        logging.Logger: Configured logger
    """
    # Create logs directory if it doesn't exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Configure logging
    log_level = getattr(logging, level.upper())
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='a'),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging configured. Level: {level}, File: {log_file}")
    
    return logger


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        Dict[str, Any]: Configuration dictionary
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Error parsing configuration file: {e}")


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config (Dict[str, Any]): Configuration dictionary
        config_path (str): Path to save configuration
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def save_json(data: Dict[str, Any], file_path: str) -> None:
    """
    Save data to JSON file.
    
    Args:
        data (Dict[str, Any]): Data to save
        file_path (str): Path to save file
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # Handle numpy types for JSON serialization
    def json_serializer(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, datetime):
            return obj.isoformat()
        return str(obj)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=json_serializer, ensure_ascii=False)


def load_json(file_path: str) -> Dict[str, Any]:
    """
    Load data from JSON file.
    
    Args:
        file_path (str): Path to JSON file
        
    Returns:
        Dict[str, Any]: Loaded data
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def validate_data_path(data_path: str) -> bool:
    """
    Validate if data file exists and is accessible.
    
    Args:
        data_path (str): Path to data file
        
    Returns:
        bool: True if file is valid
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    if not data_path.lower().endswith('.csv'):
        raise ValueError(f"Only CSV files are supported. Got: {data_path}")
    
    # Try to read first few rows
    try:
        pd.read_csv(data_path, nrows=5)
        return True
    except Exception as e:
        raise ValueError(f"Error reading data file: {e}")


def create_project_structure() -> None:
    """Create the complete project directory structure."""
    directories = [
        "src",
        "data/raw",
        "data/processed", 
        "models",
        "config",
        "notebooks",
        "tests",
        "api",
        "logs",
        "results"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


def get_model_metrics_summary(metrics: Dict[str, float]) -> str:
    """
    Get a formatted summary of model metrics.
    
    Args:
        metrics (Dict[str, float]): Model metrics dictionary
        
    Returns:
        str: Formatted metrics summary
    """
    summary = "Model Performance Summary:\n"
    summary += "-" * 30 + "\n"
    
    key_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    for metric in key_metrics:
        if metric in metrics:
            summary += f"{metric.capitalize():>12}: {metrics[metric]:.4f}\n"
    
    return summary


def calculate_fraud_percentage(y: pd.Series) -> float:
    """
    Calculate the percentage of fraudulent transactions.
    
    Args:
        y (pd.Series): Target variable (0: legitimate, 1: fraud)
        
    Returns:
        float: Fraud percentage
    """
    return (y.sum() / len(y)) * 100


def print_data_info(df: pd.DataFrame, name: str = "Dataset") -> None:
    """
    Print comprehensive information about a dataset.
    
    Args:
        df (pd.DataFrame): Dataset
        name (str): Name for the dataset
    """
    print(f"\n=== {name} Information ===")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Data types:\n{df.dtypes}")
    print(f"Missing values:\n{df.isnull().sum()}")
    
    if 'Class' in df.columns:
        fraud_pct = calculate_fraud_percentage(df['Class'])
        print(f"Fraud percentage: {fraud_pct:.2f}%")
        print(f"Class distribution:\n{df['Class'].value_counts()}")


def format_execution_time(start_time: datetime, end_time: Optional[datetime] = None) -> str:
    """
    Format execution time in a readable format.
    
    Args:
        start_time (datetime): Start time
        end_time (Optional[datetime]): End time. If None, uses current time.
        
    Returns:
        str: Formatted execution time
    """
    if end_time is None:
        end_time = datetime.now()
    
    duration = end_time - start_time
    
    hours = duration.seconds // 3600
    minutes = (duration.seconds % 3600) // 60
    seconds = duration.seconds % 60
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration dictionary.
    
    Args:
        config (Dict[str, Any]): Configuration to validate
        
    Returns:
        bool: True if configuration is valid
        
    Raises:
        ValueError: If configuration is invalid
    """
    required_sections = ['model', 'data', 'evaluation']
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")
    
    # Validate model section
    if 'algorithms' not in config['model']:
        raise ValueError("Missing 'algorithms' in model configuration")
    
    if not isinstance(config['model']['algorithms'], list):
        raise ValueError("'algorithms' must be a list")
    
    # Validate data section
    if 'target_column' not in config['data']:
        raise ValueError("Missing 'target_column' in data configuration")
    
    return True


def get_available_algorithms() -> Dict[str, str]:
    """
    Get dictionary of available algorithms and their descriptions.
    
    Returns:
        Dict[str, str]: Algorithm names and descriptions
    """
    return {
        'logistic_regression': 'Logistic Regression - Linear classifier with L1/L2 regularization',
        'random_forest': 'Random Forest - Ensemble of decision trees with bagging',
        'xgboost': 'XGBoost - Gradient boosting with advanced regularization',
        'lightgbm': 'LightGBM - Fast gradient boosting with categorical feature support'
    }


def print_algorithm_info() -> None:
    """Print information about available algorithms."""
    algorithms = get_available_algorithms()
    
    print("\nAvailable Algorithms:")
    print("=" * 50)
    
    for name, description in algorithms.items():
        print(f"{name:>20}: {description}")
    
    print("=" * 50)


class ConfigManager:
    """Utility class for managing configuration files."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize ConfigManager.
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config_path = config_path
        self.config = None
        
    def load(self) -> Dict[str, Any]:
        """Load configuration from file."""
        self.config = load_config(self.config_path)
        validate_config(self.config)
        return self.config
    
    def save(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Save configuration to file.
        
        Args:
            config (Optional[Dict[str, Any]]): Configuration to save. If None, uses current config.
        """
        if config is not None:
            validate_config(config)
            self.config = config
        
        if self.config is None:
            raise ValueError("No configuration to save")
        
        save_config(self.config, self.config_path)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key (str): Configuration key (supports dot notation, e.g., 'model.algorithms')
            default (Any): Default value if key not found
            
        Returns:
            Any: Configuration value
        """
        if self.config is None:
            self.load()
        
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value by key.
        
        Args:
            key (str): Configuration key (supports dot notation)
            value (Any): Value to set
        """
        if self.config is None:
            self.load()
        
        keys = key.split('.')
        config_ref = self.config
        
        for k in keys[:-1]:
            if k not in config_ref:
                config_ref[k] = {}
            config_ref = config_ref[k]
        
        config_ref[keys[-1]] = value