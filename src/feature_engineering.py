"""
Feature Engineering Module

Handles feature scaling, selection, and engineering for credit card fraud detection.
Implements advanced preprocessing techniques to improve model performance.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional, List
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Handles feature engineering, scaling, and selection operations.
    
    Attributes:
        config (dict): Configuration parameters for feature engineering
        scaler: Fitted scaler object for feature scaling
        selector: Fitted selector object for feature selection
        feature_names (List[str]): Names of selected features
    """
    
    def __init__(self, config: dict):
        """
        Initialize FeatureEngineer with configuration.
        
        Args:
            config (dict): Configuration dictionary containing feature engineering parameters
        """
        self.config = config
        self.scaler = None
        self.selector = None
        self.feature_names = None
        
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features from the Time column.
        
        Args:
            df (pd.DataFrame): Input dataframe with Time column
            
        Returns:
            pd.DataFrame: Dataframe with additional time features
        """
        df_copy = df.copy()
        
        if 'Time' in df_copy.columns:
            # Convert time to hours, days, etc.
            df_copy['Hour'] = (df_copy['Time'] / 3600) % 24
            df_copy['Day'] = (df_copy['Time'] / (3600 * 24)) % 7
            df_copy['Is_Weekend'] = df_copy['Day'].apply(lambda x: 1 if x >= 5 else 0)
            df_copy['Is_Night'] = df_copy['Hour'].apply(lambda x: 1 if x < 6 or x > 22 else 0)
            
            logger.info("Time-based features created: Hour, Day, Is_Weekend, Is_Night")
        
        return df_copy
    
    def create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create amount-based features for better fraud detection.
        
        Args:
            df (pd.DataFrame): Input dataframe with Amount column
            
        Returns:
            pd.DataFrame: Dataframe with additional amount features
        """
        df_copy = df.copy()
        
        if 'Amount' in df_copy.columns:
            # Log transformation for skewed amount distribution
            df_copy['Amount_Log'] = np.log1p(df_copy['Amount'])
            
            # Amount categories
            df_copy['Amount_Category'] = pd.cut(
                df_copy['Amount'], 
                bins=[0, 10, 50, 100, 500, float('inf')], 
                labels=[0, 1, 2, 3, 4]
            ).astype(int)
            
            # High amount flag
            amount_95_percentile = df_copy['Amount'].quantile(0.95)
            df_copy['Is_High_Amount'] = (df_copy['Amount'] > amount_95_percentile).astype(int)
            
            logger.info("Amount-based features created: Amount_Log, Amount_Category, Is_High_Amount")
        
        return df_copy
    
    def detect_outliers(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Detect and flag outliers using IQR method.
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (Optional[List[str]]): Columns to check for outliers. If None, check all numeric columns.
            
        Returns:
            pd.DataFrame: Dataframe with outlier flags
        """
        df_copy = df.copy()
        
        if columns is None:
            columns = df_copy.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in columns:
            if col in df_copy.columns:
                Q1 = df_copy[col].quantile(0.25)
                Q3 = df_copy[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                df_copy[f'{col}_Outlier'] = ((df_copy[col] < lower_bound) | 
                                            (df_copy[col] > upper_bound)).astype(int)
        
        logger.info(f"Outlier detection completed for columns: {columns}")
        return df_copy
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Scale features using configured scaling method.
        
        Args:
            X_train (pd.DataFrame): Training features
            X_test (pd.DataFrame): Testing features
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Scaled training and testing features
        """
        scaling_config = self.config.get('features', {}).get('scaling', {})
        method = scaling_config.get('method', 'standard')
        columns_to_scale = scaling_config.get('columns', ['Amount', 'Time'])
        
        # Handle 'all' case
        if columns_to_scale == 'all':
            columns_to_scale = X_train.select_dtypes(include=[np.number]).columns.tolist()
        
        # Filter columns that actually exist in the data
        columns_to_scale = [col for col in columns_to_scale if col in X_train.columns]
        
        if method == 'none' or not columns_to_scale:
            logger.info("No scaling applied")
            return X_train, X_test
        
        # Initialize scaler
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            logger.warning(f"Unknown scaling method: {method}. Using StandardScaler.")
            self.scaler = StandardScaler()
        
        # Create copies to avoid modifying original data
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        # Fit on training data and transform both sets
        X_train_scaled[columns_to_scale] = self.scaler.fit_transform(X_train[columns_to_scale])
        X_test_scaled[columns_to_scale] = self.scaler.transform(X_test[columns_to_scale])
        
        logger.info(f"Features scaled using {method} method. Columns: {columns_to_scale}")
        return X_train_scaled, X_test_scaled
    
    def select_features(self, X_train: pd.DataFrame, y_train: pd.Series, 
                       X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Select features using configured selection method.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            X_test (pd.DataFrame): Testing features
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Selected training and testing features
        """
        selection_config = self.config.get('features', {}).get('selection', {})
        
        if not selection_config.get('enabled', False):
            logger.info("Feature selection disabled")
            return X_train, X_test
        
        method = selection_config.get('method', 'selectkbest')
        k_features = selection_config.get('k_features', 20)
        
        if method == 'selectkbest':
            self.selector = SelectKBest(score_func=f_classif, k=k_features)
        elif method == 'rfe':
            estimator = LogisticRegression(random_state=self.config['model']['random_state'])
            self.selector = RFE(estimator=estimator, n_features_to_select=k_features)
        elif method == 'lasso':
            # Feature selection based on Lasso regularization
            from sklearn.feature_selection import SelectFromModel
            from sklearn.linear_model import LassoCV
            
            lasso = LassoCV(random_state=self.config['model']['random_state'])
            self.selector = SelectFromModel(lasso)
        else:
            logger.warning(f"Unknown selection method: {method}. Skipping feature selection.")
            return X_train, X_test
        
        # Fit selector and transform data
        X_train_selected = pd.DataFrame(
            self.selector.fit_transform(X_train, y_train),
            index=X_train.index
        )
        X_test_selected = pd.DataFrame(
            self.selector.transform(X_test),
            index=X_test.index
        )
        
        # Get selected feature names
        if hasattr(self.selector, 'get_support'):
            selected_mask = self.selector.get_support()
            self.feature_names = X_train.columns[selected_mask].tolist()
            X_train_selected.columns = self.feature_names
            X_test_selected.columns = self.feature_names
        else:
            self.feature_names = [f'feature_{i}' for i in range(X_train_selected.shape[1])]
            X_train_selected.columns = self.feature_names
            X_test_selected.columns = self.feature_names
        
        logger.info(f"Feature selection completed using {method}. "
                   f"Selected {len(self.feature_names)} features from {X_train.shape[1]}")
        logger.info(f"Selected features: {self.feature_names[:10]}{'...' if len(self.feature_names) > 10 else ''}")
        
        return X_train_selected, X_test_selected
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering techniques.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with engineered features
        """
        logger.info("Starting feature engineering")
        
        # Create time-based features
        df_engineered = self.create_time_features(df)
        
        # Create amount-based features
        df_engineered = self.create_amount_features(df_engineered)
        
        # Detect outliers
        df_engineered = self.detect_outliers(df_engineered, ['Amount', 'Time'])
        
        logger.info(f"Feature engineering completed. Features: {df_engineered.shape[1]}")
        return df_engineered
    
    def transform_pipeline(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                          y_train: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Complete feature transformation pipeline.
        
        Args:
            X_train (pd.DataFrame): Training features
            X_test (pd.DataFrame): Testing features
            y_train (pd.Series): Training target
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Transformed training and testing features
        """
        logger.info("Starting feature transformation pipeline")
        
        # Engineer features
        X_train_engineered = self.engineer_features(X_train)
        X_test_engineered = self.engineer_features(X_test)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train_engineered, X_test_engineered)
        
        # Select features
        X_train_final, X_test_final = self.select_features(X_train_scaled, y_train, X_test_scaled)
        
        logger.info("Feature transformation pipeline completed")
        return X_train_final, X_test_final