"""
Data Processing Module

Handles data loading, cleaning, and initial preprocessing for credit card fraud detection.
Implements CRISP-DM data understanding and preparation phases.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler, SMOTE

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Handles data loading, cleaning, and preprocessing operations.
    
    Attributes:
        config (dict): Configuration parameters for data processing
        data (pd.DataFrame): Raw loaded data
        processed_data (pd.DataFrame): Processed data ready for modeling
    """
    
    def __init__(self, config: dict):
        """
        Initialize DataProcessor with configuration.
        
        Args:
            config (dict): Configuration dictionary containing data processing parameters
        """
        self.config = config
        self.data = None
        self.processed_data = None
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load credit card transaction data from CSV file.
        
        Args:
            file_path (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded data
            
        Raises:
            FileNotFoundError: If file doesn't exist
            pd.errors.EmptyDataError: If file is empty
        """
        try:
            logger.info(f"Loading data from {file_path}")
            self.data = pd.read_csv(file_path)
            logger.info(f"Data loaded successfully. Shape: {self.data.shape}")
            return self.data
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except pd.errors.EmptyDataError:
            logger.error(f"Empty file: {file_path}")
            raise
    
    def explore_data(self) -> dict:
        """
        Perform basic data exploration and return summary statistics.
        
        Returns:
            dict: Dictionary containing data exploration results
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        exploration_results = {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'null_counts': self.data.isnull().sum().to_dict(),
            'class_distribution': self.data[self.config['data']['target_column']].value_counts().to_dict(),
            'fraud_percentage': (self.data[self.config['data']['target_column']].sum() / len(self.data)) * 100
        }
        
        logger.info(f"Data exploration completed. Fraud percentage: {exploration_results['fraud_percentage']:.2f}%")
        return exploration_results
    
    def check_data_quality(self) -> dict:
        """
        Check data quality and identify potential issues.
        
        Returns:
            dict: Data quality report
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        quality_report = {
            'missing_values': self.data.isnull().sum().sum(),
            'duplicate_rows': self.data.duplicated().sum(),
            'infinite_values': np.isinf(self.data.select_dtypes(include=[np.number])).sum().sum(),
            'negative_amounts': (self.data['Amount'] < 0).sum() if 'Amount' in self.data.columns else 0
        }
        
        logger.info(f"Data quality check completed. Issues found: {sum(quality_report.values())}")
        return quality_report
    
    def balance_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Balance the dataset using specified balancing method.
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target variable
            
        Returns:
            Tuple[pd.DataFrame, pd.Series]: Balanced features and target
        """
        balancing_config = self.config['data']['balancing']
        method = balancing_config['method']
        ratio = balancing_config.get('ratio', 1.0)
        
        logger.info(f"Balancing data using {method} with ratio {ratio}")
        
        if method == "undersampling":
            sampler = RandomUnderSampler(sampling_strategy=ratio, random_state=self.config['model']['random_state'])
        elif method == "oversampling":
            sampler = RandomOverSampler(sampling_strategy=ratio, random_state=self.config['model']['random_state'])
        elif method == "smote":
            sampler = SMOTE(sampling_strategy=ratio, random_state=self.config['model']['random_state'])
        else:
            logger.warning(f"Unknown balancing method: {method}. Returning original data.")
            return X, y
        
        X_balanced, y_balanced = sampler.fit_resample(X, y)
        logger.info(f"Data balanced. New shape: {X_balanced.shape}")
        logger.info(f"Class distribution after balancing: {pd.Series(y_balanced).value_counts().to_dict()}")
        
        return X_balanced, y_balanced
    
    def split_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and testing sets.
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target variable
            
        Returns:
            Tuple: X_train, X_test, y_train, y_test
        """
        test_size = self.config['model']['test_size']
        random_state = self.config['model']['random_state']
        
        logger.info(f"Splitting data with test_size={test_size}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        
        logger.info(f"Data split completed. Train: {X_train.shape}, Test: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def prepare_features_target(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target variables from loaded data.
        
        Returns:
            Tuple[pd.DataFrame, pd.Series]: Features (X) and target (y)
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        target_column = self.config['data']['target_column']
        feature_columns = self.config['data']['feature_columns']
        
        if feature_columns == "auto":
            # Use all columns except target
            X = self.data.drop(target_column, axis=1)
        else:
            # Use specified columns
            X = self.data[feature_columns]
        
        y = self.data[target_column]
        
        logger.info(f"Features prepared. Shape: {X.shape}")
        logger.info(f"Target prepared. Shape: {y.shape}")
        
        return X, y
    
    def process_pipeline(self, file_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Complete data processing pipeline from loading to splitting.
        
        Args:
            file_path (str): Path to the data file
            
        Returns:
            Tuple: X_train, X_test, y_train, y_test (balanced and split data)
        """
        # Load and explore data
        self.load_data(file_path)
        self.explore_data()
        self.check_data_quality()
        
        # Prepare features and target
        X, y = self.prepare_features_target()
        
        # Balance data if configured
        if self.config['data']['balancing']['method'] != 'none':
            X, y = self.balance_data(X, y)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        logger.info("Data processing pipeline completed successfully")
        return X_train, X_test, y_train, y_test