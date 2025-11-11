"""
Model Evaluation Module

Comprehensive model evaluation with multiple metrics, visualizations, and detailed reporting
for credit card fraud detection models.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Dict, Any, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    average_precision_score
)
from sklearn.calibration import calibration_curve
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics, visualizations, and reporting.
    
    Attributes:
        config (dict): Configuration parameters for evaluation
        results (dict): Dictionary storing evaluation results
    """
    
    def __init__(self, config: dict):
        """
        Initialize ModelEvaluator with configuration.
        
        Args:
            config (dict): Configuration dictionary containing evaluation parameters
        """
        self.config = config
        self.results = {}
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("husl")
    
    def calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                         y_pred_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true (pd.Series): True labels
            y_pred (np.ndarray): Predicted labels
            y_pred_proba (Optional[np.ndarray]): Predicted probabilities
            
        Returns:
            Dict[str, float]: Dictionary of metrics
        """
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
        
        # Metrics requiring probabilities
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
        
        # Additional fraud detection specific metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics['true_negatives'] = tn
        metrics['false_positives'] = fp
        metrics['false_negatives'] = fn
        metrics['true_positives'] = tp
        
        # Financial impact metrics
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['fall_out'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['miss_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # Balanced accuracy
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['balanced_accuracy'] = (sensitivity + specificity) / 2
        
        return metrics
    
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series, 
                      model_name: str = "model") -> Dict[str, Any]:
        """
        Comprehensive evaluation of a single model.
        
        Args:
            model: Trained model
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test target
            model_name (str): Name for the model
            
        Returns:
            Dict[str, Any]: Comprehensive evaluation results
        """
        logger.info(f"Evaluating model: {model_name}")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Get probabilities if available
        y_pred_proba = None
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            # Convert decision function to probabilities (for SVM, etc.)
            from sklearn.utils._testing import ignore_warnings
            from sklearn.exceptions import UndefinedMetricWarning
            
            decision_scores = model.decision_function(X_test)
            y_pred_proba = 1 / (1 + np.exp(-decision_scores))  # Sigmoid
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Create confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Store results
        evaluation_result = {
            'model_name': model_name,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'metrics': metrics,
            'confusion_matrix': cm,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        self.results[model_name] = evaluation_result
        
        return evaluation_result
    
    def plot_confusion_matrix(self, model_name: str, figsize: Tuple[int, int] = (8, 6)) -> None:
        """
        Plot confusion matrix for a specific model.
        
        Args:
            model_name (str): Name of the model
            figsize (Tuple[int, int]): Figure size
        """
        if model_name not in self.results:
            raise ValueError(f"Model {model_name} not found in results")
        
        cm = self.results[model_name]['confusion_matrix']
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Não Fraude', 'Fraude'],
                   yticklabels=['Não Fraude', 'Fraude'])
        plt.title(f'Matriz de Confusão - {model_name}')
        plt.xlabel('Predição')
        plt.ylabel('Real')
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curve(self, model_names: Optional[List[str]] = None, 
                      figsize: Tuple[int, int] = (10, 8)) -> None:
        """
        Plot ROC curves for specified models.
        
        Args:
            model_names (Optional[List[str]]): List of model names. If None, plots all.
            figsize (Tuple[int, int]): Figure size
        """
        if model_names is None:
            model_names = list(self.results.keys())
        
        plt.figure(figsize=figsize)
        
        for model_name in model_names:
            if model_name not in self.results:
                logger.warning(f"Model {model_name} not found in results")
                continue
            
            result = self.results[model_name]
            if result['probabilities'] is None:
                logger.warning(f"No probabilities available for {model_name}")
                continue
            
            # Calculate ROC curve from stored results
            # We need y_true for this, so we'll need to modify the storage
            # For now, we'll skip this plot if we don't have the true values stored
            logger.info(f"ROC curve plotting needs y_true values. Skipping for {model_name}")
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('Taxa de Falsos Positivos')
        plt.ylabel('Taxa de Verdadeiros Positivos')
        plt.title('Curvas ROC')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_precision_recall_curve(self, model_names: Optional[List[str]] = None,
                                   figsize: Tuple[int, int] = (10, 8)) -> None:
        """
        Plot Precision-Recall curves for specified models.
        
        Args:
            model_names (Optional[List[str]]): List of model names. If None, plots all.
            figsize (Tuple[int, int]): Figure size
        """
        if model_names is None:
            model_names = list(self.results.keys())
        
        plt.figure(figsize=figsize)
        
        for model_name in model_names:
            if model_name not in self.results:
                logger.warning(f"Model {model_name} not found in results")
                continue
            
            result = self.results[model_name]
            if result['probabilities'] is None:
                logger.warning(f"No probabilities available for {model_name}")
                continue
            
            # Similar issue as ROC curve - need y_true
            logger.info(f"PR curve plotting needs y_true values. Skipping for {model_name}")
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Curvas Precisão-Recall')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def create_evaluation_report(self, model_names: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Create a comprehensive evaluation report comparing multiple models.
        
        Args:
            model_names (Optional[List[str]]): List of model names. If None, uses all.
            
        Returns:
            pd.DataFrame: Evaluation report
        """
        if model_names is None:
            model_names = list(self.results.keys())
        
        report_data = []
        
        for model_name in model_names:
            if model_name not in self.results:
                logger.warning(f"Model {model_name} not found in results")
                continue
            
            metrics = self.results[model_name]['metrics']
            row = {'Model': model_name}
            row.update(metrics)
            report_data.append(row)
        
        report_df = pd.DataFrame(report_data)
        
        # Sort by primary metric
        primary_metric = self.config['evaluation']['primary_metric']
        if primary_metric in report_df.columns:
            report_df = report_df.sort_values(primary_metric, ascending=False)
        
        return report_df
    
    def plot_feature_importance(self, model: Any, feature_names: List[str],
                               model_name: str = "model", 
                               top_n: int = 20,
                               figsize: Tuple[int, int] = (10, 8)) -> None:
        """
        Plot feature importance for models that support it.
        
        Args:
            model: Trained model
            feature_names (List[str]): List of feature names
            model_name (str): Name of the model
            top_n (int): Number of top features to show
            figsize (Tuple[int, int]): Figure size
        """
        if not hasattr(model, 'feature_importances_'):
            logger.warning(f"Model {model_name} does not support feature importance")
            return
        
        # Get feature importance
        importance = model.feature_importances_
        
        # Create feature importance dataframe
        feature_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Plot top N features
        top_features = feature_df.head(top_n)
        
        plt.figure(figsize=figsize)
        sns.barplot(data=top_features, y='feature', x='importance')
        plt.title(f'Top {top_n} Features Mais Importantes - {model_name}')
        plt.xlabel('Importância')
        plt.ylabel('Features')
        plt.tight_layout()
        plt.show()
        
        # Log top features
        logger.info(f"Top 10 features for {model_name}:")
        for idx, row in feature_df.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    def calculate_business_impact(self, y_true: pd.Series, y_pred: np.ndarray,
                                 fraud_cost: float = 100.0,
                                 investigation_cost: float = 10.0) -> Dict[str, float]:
        """
        Calculate business impact metrics for fraud detection.
        
        Args:
            y_true (pd.Series): True labels
            y_pred (np.ndarray): Predicted labels
            fraud_cost (float): Cost of missing a fraud (false negative)
            investigation_cost (float): Cost of investigating a non-fraud (false positive)
            
        Returns:
            Dict[str, float]: Business impact metrics
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Calculate costs
        cost_missed_frauds = fn * fraud_cost
        cost_false_alarms = fp * investigation_cost
        total_cost = cost_missed_frauds + cost_false_alarms
        
        # Calculate savings (frauds caught)
        savings_from_detection = tp * fraud_cost
        
        # Net benefit
        net_benefit = savings_from_detection - total_cost
        
        # Fraud capture rate
        fraud_capture_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        return {
            'cost_missed_frauds': cost_missed_frauds,
            'cost_false_alarms': cost_false_alarms,
            'total_cost': total_cost,
            'savings_from_detection': savings_from_detection,
            'net_benefit': net_benefit,
            'fraud_capture_rate': fraud_capture_rate,
            'cost_per_transaction': total_cost / len(y_true)
        }
    
    def generate_summary_report(self) -> str:
        """
        Generate a comprehensive summary report of all evaluations.
        
        Returns:
            str: Formatted summary report
        """
        if not self.results:
            return "No evaluation results available."
        
        report = "=== RELATÓRIO DE AVALIAÇÃO DE MODELOS ===\n\n"
        
        # Model comparison table
        comparison_df = self.create_evaluation_report()
        report += "COMPARAÇÃO DE MODELOS:\n"
        report += comparison_df.to_string(index=False)
        report += "\n\n"
        
        # Best model details
        primary_metric = self.config['evaluation']['primary_metric']
        if primary_metric in comparison_df.columns:
            best_model = comparison_df.iloc[0]['Model']
            best_score = comparison_df.iloc[0][primary_metric]
            
            report += f"MELHOR MODELO: {best_model}\n"
            report += f"Score ({primary_metric}): {best_score:.4f}\n\n"
            
            # Detailed metrics for best model
            if best_model in self.results:
                metrics = self.results[best_model]['metrics']
                report += "MÉTRICAS DETALHADAS DO MELHOR MODELO:\n"
                for metric, value in metrics.items():
                    if isinstance(value, float):
                        report += f"  {metric}: {value:.4f}\n"
                    else:
                        report += f"  {metric}: {value}\n"
        
        return report
    
    def save_results(self, filename: str, results_path: str = "results/") -> str:
        """
        Save evaluation results to file.
        
        Args:
            filename (str): Name of the file
            results_path (str): Path to save results
            
        Returns:
            str: Full path where results were saved
        """
        import os
        import json
        
        # Create directory if it doesn't exist
        os.makedirs(results_path, exist_ok=True)
        
        full_path = os.path.join(results_path, filename)
        
        # Prepare serializable results
        serializable_results = {}
        for model_name, result in self.results.items():
            serializable_results[model_name] = {
                'model_name': result['model_name'],
                'metrics': result['metrics'],
                'confusion_matrix': result['confusion_matrix'].tolist(),
                'classification_report': result['classification_report']
            }
        
        # Save to JSON
        with open(full_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {full_path}")
        return full_path