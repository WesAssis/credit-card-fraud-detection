"""
Main ML Pipeline

Orchestrates the complete machine learning pipeline for credit card fraud detection.
Integrates data processing, feature engineering, model training, and evaluation.
"""

import yaml
import logging
import os
import sys
from typing import Dict, Any, Optional
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from data_processing import DataProcessor
from feature_engineering import FeatureEngineer
from model_training import ModelTrainer
from evaluation import ModelEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/fraud_detection.log', mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class FraudDetectionPipeline:
    """
    Complete ML pipeline for credit card fraud detection.
    
    Orchestrates data processing, feature engineering, model training, and evaluation
    following CRISP-DM methodology.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the ML pipeline with configuration.
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
        
        # Initialize components
        self.data_processor = DataProcessor(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        self.model_trainer = ModelTrainer(self.config)
        self.evaluator = ModelEvaluator(self.config)
        
        # Pipeline results
        self.results = {}
        
        # Create necessary directories
        self._create_directories()
        
        logger.info("FraudDetectionPipeline initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Returns:
            Dict[str, Any]: Configuration dictionary
        """
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {self.config_path}")
            return config
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {self.config_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}")
            raise
    
    def _create_directories(self) -> None:
        """Create necessary directories for the pipeline."""
        directories = [
            "logs",
            "data/processed",
            "models",
            "results"
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        
        logger.info("Required directories created/verified")
    
    def run_data_processing(self, data_path: Optional[str] = None) -> None:
        """
        Execute data processing phase.
        
        Args:
            data_path (Optional[str]): Path to data file. If None, uses config path.
        """
        logger.info("=== STARTING DATA PROCESSING PHASE ===")
        
        if data_path is None:
            data_path = self.config['data']['raw_data_path']
        
        # Process data
        X_train, X_test, y_train, y_test = self.data_processor.process_pipeline(data_path)
        
        # Store processed data
        self.results['data'] = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test
        }
        
        logger.info("Data processing phase completed")
    
    def run_feature_engineering(self) -> None:
        """Execute feature engineering phase."""
        logger.info("=== STARTING FEATURE ENGINEERING PHASE ===")
        
        if 'data' not in self.results:
            raise ValueError("Data processing must be completed first")
        
        X_train = self.results['data']['X_train']
        X_test = self.results['data']['X_test']
        y_train = self.results['data']['y_train']
        
        # Apply feature engineering
        X_train_engineered, X_test_engineered = self.feature_engineer.transform_pipeline(
            X_train, X_test, y_train
        )
        
        # Update results with engineered features
        self.results['features'] = {
            'X_train': X_train_engineered,
            'X_test': X_test_engineered,
            'feature_names': list(X_train_engineered.columns)
        }
        
        logger.info("Feature engineering phase completed")
    
    def run_model_training(self) -> None:
        """Execute model training phase."""
        logger.info("=== STARTING MODEL TRAINING PHASE ===")
        
        if 'features' not in self.results:
            raise ValueError("Feature engineering must be completed first")
        
        X_train = self.results['features']['X_train']
        y_train = self.results['data']['y_train']
        
        # Train models
        trained_models = self.model_trainer.train_multiple_models(X_train, y_train)
        
        # Store trained models
        self.results['models'] = trained_models
        self.results['best_model'] = self.model_trainer.best_model
        
        # Get model comparison
        comparison_df = self.model_trainer.get_model_comparison()
        self.results['model_comparison'] = comparison_df
        
        logger.info("Model training phase completed")
        logger.info(f"Best model: {comparison_df.iloc[0]['Algorithm']} "
                   f"with {self.config['evaluation']['primary_metric']}: "
                   f"{comparison_df.iloc[0][f\"{self.config['evaluation']['primary_metric']}_mean\"]:.4f}")
    
    def run_evaluation(self) -> None:
        """Execute model evaluation phase."""
        logger.info("=== STARTING MODEL EVALUATION PHASE ===")
        
        if 'models' not in self.results:
            raise ValueError("Model training must be completed first")
        
        X_test = self.results['features']['X_test']
        y_test = self.results['data']['y_test']
        
        # Evaluate each trained model
        for algorithm, model_info in self.results['models'].items():
            model = model_info['model']
            self.evaluator.evaluate_model(model, X_test, y_test, algorithm)
        
        # Create evaluation report
        evaluation_report = self.evaluator.create_evaluation_report()
        self.results['evaluation_report'] = evaluation_report
        
        logger.info("Model evaluation phase completed")
    
    def save_models(self) -> None:
        """Save trained models to disk."""
        logger.info("=== SAVING MODELS ===")
        
        if 'models' not in self.results:
            logger.warning("No models to save")
            return
        
        saved_models = {}
        
        # Save all models
        for algorithm, model_info in self.results['models'].items():
            model = model_info['model']
            filename = f"{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            saved_path = self.model_trainer.save_model(model, filename)
            saved_models[algorithm] = saved_path
        
        # Save best model with special name
        if self.results.get('best_model'):
            best_model_path = self.model_trainer.save_best_model()
            saved_models['best_model'] = best_model_path
        
        self.results['saved_models'] = saved_models
        logger.info(f"Models saved: {list(saved_models.keys())}")
    
    def generate_report(self) -> str:
        """
        Generate comprehensive pipeline report.
        
        Returns:
            str: Formatted report
        """
        logger.info("=== GENERATING FINAL REPORT ===")
        
        report = "=" * 60 + "\n"
        report += "RELATÓRIO COMPLETO - DETECÇÃO DE FRAUDE EM CARTÃO DE CRÉDITO\n"
        report += "=" * 60 + "\n\n"
        
        # Pipeline configuration
        report += "CONFIGURAÇÃO DO PIPELINE:\n"
        report += f"  Algoritmos treinados: {', '.join(self.config['model']['algorithms'])}\n"
        report += f"  Métrica primária: {self.config['evaluation']['primary_metric']}\n"
        report += f"  Cross-validation folds: {self.config['model']['cv_folds']}\n"
        report += f"  Hyperparameter tuning: {self.config['model']['hyperparameter_tuning']['enabled']}\n\n"
        
        # Data information
        if 'data' in self.results:
            X_train = self.results['data']['X_train']
            X_test = self.results['data']['X_test']
            y_train = self.results['data']['y_train']
            y_test = self.results['data']['y_test']
            
            report += "INFORMAÇÕES DOS DADOS:\n"
            report += f"  Tamanho do treino: {X_train.shape[0]} amostras\n"
            report += f"  Tamanho do teste: {X_test.shape[0]} amostras\n"
            report += f"  Features finais: {X_train.shape[1]}\n"
            report += f"  Distribuição treino: {y_train.value_counts().to_dict()}\n"
            report += f"  Distribuição teste: {y_test.value_counts().to_dict()}\n\n"
        
        # Model comparison
        if 'model_comparison' in self.results:
            report += "COMPARAÇÃO DE MODELOS (Cross-Validation):\n"
            comparison_df = self.results['model_comparison']
            report += comparison_df.to_string(index=False)
            report += "\n\n"
        
        # Evaluation results
        if 'evaluation_report' in self.results:
            report += "AVALIAÇÃO NO CONJUNTO DE TESTE:\n"
            eval_report = self.results['evaluation_report']
            report += eval_report.to_string(index=False)
            report += "\n\n"
        
        # Best model details
        if 'best_model' in self.results and 'evaluation_report' in self.results:
            best_model_name = self.results['evaluation_report'].iloc[0]['Model']
            report += f"MELHOR MODELO: {best_model_name}\n"
            
            if best_model_name in self.evaluator.results:
                metrics = self.evaluator.results[best_model_name]['metrics']
                report += "MÉTRICAS DETALHADAS:\n"
                for metric, value in metrics.items():
                    if isinstance(value, float):
                        report += f"  {metric}: {value:.4f}\n"
                    else:
                        report += f"  {metric}: {value}\n"
        
        # Saved models
        if 'saved_models' in self.results:
            report += "\nMODELOS SALVOS:\n"
            for model_name, path in self.results['saved_models'].items():
                report += f"  {model_name}: {path}\n"
        
        report += "\n" + "=" * 60 + "\n"
        report += f"Relatório gerado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += "=" * 60 + "\n"
        
        return report
    
    def run_complete_pipeline(self, data_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Run the complete ML pipeline from start to finish.
        
        Args:
            data_path (Optional[str]): Path to data file
            
        Returns:
            Dict[str, Any]: Complete pipeline results
        """
        logger.info("=== STARTING COMPLETE ML PIPELINE ===")
        start_time = datetime.now()
        
        try:
            # Execute all phases
            self.run_data_processing(data_path)
            self.run_feature_engineering()
            self.run_model_training()
            self.run_evaluation()
            self.save_models()
            
            # Generate and save report
            final_report = self.generate_report()
            
            # Save report to file
            report_path = f"results/fraud_detection_report_{start_time.strftime('%Y%m%d_%H%M%S')}.txt"
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(final_report)
            
            self.results['report_path'] = report_path
            self.results['execution_time'] = datetime.now() - start_time
            
            logger.info(f"Pipeline completed successfully in {self.results['execution_time']}")
            logger.info(f"Report saved to: {report_path}")
            
            # Print summary
            print("\n" + "=" * 60)
            print("PIPELINE EXECUTADO COM SUCESSO!")
            print("=" * 60)
            print(f"Tempo de execução: {self.results['execution_time']}")
            print(f"Relatório salvo em: {report_path}")
            
            if 'evaluation_report' in self.results and len(self.results['evaluation_report']) > 0:
                best_model = self.results['evaluation_report'].iloc[0]
                primary_metric = self.config['evaluation']['primary_metric']
                print(f"Melhor modelo: {best_model['Model']} ({primary_metric}: {best_model[primary_metric]:.4f})")
            
            print("=" * 60)
            
            return self.results
            
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            raise


def main():
    """Main function to run the fraud detection pipeline."""
    try:
        # Initialize and run pipeline
        pipeline = FraudDetectionPipeline()
        results = pipeline.run_complete_pipeline()
        
        return results
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()