"""
Model Training Module

Handles model training, hyperparameter tuning, and cross-validation for credit card fraud detection.
Supports multiple algorithms and automated optimization techniques.
"""

import pandas as pd
import numpy as np
import logging
import joblib
from typing import Dict, Any, Tuple, List, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import make_scorer, f1_score
import warnings

# Suppress sklearn warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Handles model training, hyperparameter tuning, and model selection.
    
    Attributes:
        config (dict): Configuration parameters for model training
        models (dict): Dictionary of trained models
        best_model: Best performing model
        best_score (float): Best cross-validation score
    """
    
    def __init__(self, config: dict):
        """
        Initialize ModelTrainer with configuration.
        
        Args:
            config (dict): Configuration dictionary containing model parameters
        """
        self.config = config
        self.models = {}
        self.best_model = None
        self.best_score = 0.0
        
    def _get_model(self, algorithm: str) -> Any:
        """
        Get model instance based on algorithm name.
        
        Args:
            algorithm (str): Name of the algorithm
            
        Returns:
            Model instance
            
        Raises:
            ValueError: If algorithm is not supported
        """
        random_state = self.config['model']['random_state']
        
        if algorithm == 'logistic_regression':
            params = self.config['model'].get('logistic_regression', {})
            return LogisticRegression(
                random_state=random_state,
                **{k: v for k, v in params.items() if k != 'random_state'}
            )
        
        elif algorithm == 'random_forest':
            params = self.config['model'].get('random_forest', {})
            # Remove hyperparameter tuning parameters
            base_params = {k: v for k, v in params.items() 
                          if not isinstance(v, list) and k != 'random_state'}
            return RandomForestClassifier(
                random_state=random_state,
                **base_params
            )
        
        elif algorithm == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ValueError("XGBoost not available. Install with: pip install xgboost")
            
            params = self.config['model'].get('xgboost', {})
            base_params = {k: v for k, v in params.items() 
                          if not isinstance(v, list) and k != 'random_state'}
            return xgb.XGBClassifier(
                random_state=random_state,
                eval_metric='logloss',
                **base_params
            )
        
        elif algorithm == 'lightgbm':
            if not LIGHTGBM_AVAILABLE:
                raise ValueError("LightGBM not available. Install with: pip install lightgbm")
            
            params = self.config['model'].get('lightgbm', {})
            base_params = {k: v for k, v in params.items() 
                          if not isinstance(v, list) and k != 'random_state'}
            return lgb.LGBMClassifier(
                random_state=random_state,
                verbosity=-1,
                **base_params
            )
        
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    def _get_hyperparameter_grid(self, algorithm: str) -> Dict[str, Any]:
        """
        Get hyperparameter grid for the specified algorithm.
        
        Args:
            algorithm (str): Name of the algorithm
            
        Returns:
            Dict[str, Any]: Hyperparameter grid
        """
        if algorithm == 'random_forest':
            params = self.config['model'].get('random_forest', {})
            return {k: v for k, v in params.items() if isinstance(v, list)}
        
        elif algorithm == 'xgboost':
            params = self.config['model'].get('xgboost', {})
            return {k: v for k, v in params.items() if isinstance(v, list)}
        
        elif algorithm == 'lightgbm':
            params = self.config['model'].get('lightgbm', {})
            return {k: v for k, v in params.items() if isinstance(v, list)}
        
        return {}
    
    def train_single_model(self, algorithm: str, X_train: pd.DataFrame, 
                          y_train: pd.Series, tune_hyperparameters: bool = True) -> Any:
        """
        Train a single model with optional hyperparameter tuning.
        
        Args:
            algorithm (str): Name of the algorithm
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            tune_hyperparameters (bool): Whether to perform hyperparameter tuning
            
        Returns:
            Trained model
        """
        logger.info(f"Training {algorithm} model")
        
        # Get base model
        model = self._get_model(algorithm)
        
        # Hyperparameter tuning
        if tune_hyperparameters and self.config['model']['hyperparameter_tuning']['enabled']:
            logger.info(f"Performing hyperparameter tuning for {algorithm}")
            
            param_grid = self._get_hyperparameter_grid(algorithm)
            
            if param_grid:
                tuning_config = self.config['model']['hyperparameter_tuning']
                scoring = tuning_config.get('scoring', 'f1')
                cv_folds = self.config['model']['cv_folds']
                
                if tuning_config['method'] == 'grid_search':
                    search = GridSearchCV(
                        model, param_grid,
                        cv=cv_folds,
                        scoring=scoring,
                        n_jobs=-1,
                        verbose=0
                    )
                else:  # randomized_search
                    n_iter = tuning_config.get('n_iter', 50)
                    search = RandomizedSearchCV(
                        model, param_grid,
                        n_iter=n_iter,
                        cv=cv_folds,
                        scoring=scoring,
                        n_jobs=-1,
                        random_state=self.config['model']['random_state'],
                        verbose=0
                    )
                
                search.fit(X_train, y_train)
                model = search.best_estimator_
                
                logger.info(f"Best parameters for {algorithm}: {search.best_params_}")
                logger.info(f"Best cross-validation score: {search.best_score_:.4f}")
            else:
                logger.info(f"No hyperparameters to tune for {algorithm}")
                model.fit(X_train, y_train)
        else:
            logger.info(f"Training {algorithm} without hyperparameter tuning")
            model.fit(X_train, y_train)
        
        return model
    
    def cross_validate_model(self, model: Any, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Perform cross-validation on a trained model.
        
        Args:
            model: Trained model
            X (pd.DataFrame): Features
            y (pd.Series): Target
            
        Returns:
            Dict[str, float]: Cross-validation results
        """
        cv_folds = self.config['model']['cv_folds']
        
        # Define scoring metrics
        scorers = {
            'accuracy': 'accuracy',
            'precision': 'precision',
            'recall': 'recall',
            'f1': 'f1',
            'roc_auc': 'roc_auc'
        }
        
        cv_results = {}
        for name, scorer in scorers.items():
            scores = cross_val_score(model, X, y, cv=cv_folds, scoring=scorer)
            cv_results[f'{name}_mean'] = scores.mean()
            cv_results[f'{name}_std'] = scores.std()
        
        return cv_results
    
    def train_multiple_models(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """
        Train multiple models and compare their performance.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            
        Returns:
            Dict[str, Any]: Dictionary of trained models
        """
        algorithms = self.config['model']['algorithms']
        
        for algorithm in algorithms:
            try:
                model = self.train_single_model(algorithm, X_train, y_train)
                
                # Perform cross-validation
                cv_results = self.cross_validate_model(model, X_train, y_train)
                
                # Store model and results
                self.models[algorithm] = {
                    'model': model,
                    'cv_results': cv_results
                }
                
                # Track best model
                primary_metric = self.config['evaluation']['primary_metric']
                score = cv_results[f'{primary_metric}_mean']
                
                if score > self.best_score:
                    self.best_score = score
                    self.best_model = model
                
                logger.info(f"{algorithm} - {primary_metric}: {score:.4f} (+/- {cv_results[f'{primary_metric}_std']:.4f})")
                
            except Exception as e:
                logger.error(f"Error training {algorithm}: {str(e)}")
                continue
        
        return self.models
    
    def get_model_comparison(self) -> pd.DataFrame:
        """
        Get comparison table of all trained models.
        
        Returns:
            pd.DataFrame: Comparison table
        """
        if not self.models:
            raise ValueError("No models trained. Call train_multiple_models() first.")
        
        comparison_data = []
        
        for algorithm, model_info in self.models.items():
            cv_results = model_info['cv_results']
            row = {'Algorithm': algorithm}
            row.update(cv_results)
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by primary metric
        primary_metric = self.config['evaluation']['primary_metric']
        comparison_df = comparison_df.sort_values(f'{primary_metric}_mean', ascending=False)
        
        return comparison_df
    
    def save_model(self, model: Any, filename: str, model_path: Optional[str] = None) -> str:
        """
        Save trained model to disk.
        
        Args:
            model: Trained model to save
            filename (str): Name of the file
            model_path (Optional[str]): Path to save the model. If None, uses config path.
            
        Returns:
            str: Path where model was saved
        """
        if model_path is None:
            model_path = self.config['persistence']['model_save_path']
        
        full_path = f"{model_path}/{filename}"
        
        try:
            joblib.dump(model, full_path)
            logger.info(f"Model saved to {full_path}")
            return full_path
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise
    
    def save_best_model(self, filename: Optional[str] = None) -> str:
        """
        Save the best performing model.
        
        Args:
            filename (Optional[str]): Filename for the model. If None, auto-generates.
            
        Returns:
            str: Path where model was saved
        """
        if self.best_model is None:
            raise ValueError("No best model available. Train models first.")
        
        if filename is None:
            primary_metric = self.config['evaluation']['primary_metric']
            filename = f"best_model_{primary_metric}_{self.best_score:.4f}.pkl"
        
        return self.save_model(self.best_model, filename)
    
    def load_model(self, model_path: str) -> Any:
        """
        Load a saved model from disk.
        
        Args:
            model_path (str): Path to the saved model
            
        Returns:
            Loaded model
        """
        try:
            model = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise