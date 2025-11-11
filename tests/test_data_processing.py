"""
Unit tests for the fraud detection data processing module.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_processing import DataProcessor


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        'data': {
            'target_column': 'Class',
            'feature_columns': 'auto',
            'balancing': {
                'method': 'undersampling',
                'ratio': 1.0
            }
        },
        'model': {
            'test_size': 0.2,
            'random_state': 42
        }
    }


@pytest.fixture
def sample_data():
    """Generate sample credit card data for testing."""
    np.random.seed(42)
    
    # Create sample data with similar structure to credit card dataset
    n_samples = 1000
    n_features = 30
    
    data = {}
    
    # Add Time and Amount columns
    data['Time'] = np.random.uniform(0, 86400, n_samples)  # 24 hours in seconds
    data['Amount'] = np.random.exponential(50, n_samples)  # Exponential distribution
    
    # Add V1-V28 (PCA components)
    for i in range(1, 29):
        data[f'V{i}'] = np.random.normal(0, 1, n_samples)
    
    # Add target column with imbalanced classes
    fraud_indices = np.random.choice(n_samples, size=50, replace=False)
    data['Class'] = np.zeros(n_samples)
    data['Class'][fraud_indices] = 1
    
    return pd.DataFrame(data)


def test_data_processor_initialization(sample_config):
    """Test DataProcessor initialization."""
    processor = DataProcessor(sample_config)
    
    assert processor.config == sample_config
    assert processor.data is None
    assert processor.processed_data is None


def test_load_data_from_dataframe(sample_config, sample_data, tmp_path):
    """Test loading data from CSV file."""
    processor = DataProcessor(sample_config)
    
    # Save sample data to temporary CSV
    csv_path = tmp_path / "test_data.csv"
    sample_data.to_csv(csv_path, index=False)
    
    # Load data
    loaded_data = processor.load_data(str(csv_path))
    
    assert isinstance(loaded_data, pd.DataFrame)
    assert loaded_data.shape == sample_data.shape
    assert list(loaded_data.columns) == list(sample_data.columns)


def test_explore_data(sample_config, sample_data, tmp_path):
    """Test data exploration functionality."""
    processor = DataProcessor(sample_config)
    
    # Save and load data
    csv_path = tmp_path / "test_data.csv"
    sample_data.to_csv(csv_path, index=False)
    processor.load_data(str(csv_path))
    
    # Explore data
    exploration_results = processor.explore_data()
    
    assert 'shape' in exploration_results
    assert 'columns' in exploration_results
    assert 'class_distribution' in exploration_results
    assert 'fraud_percentage' in exploration_results
    
    assert exploration_results['shape'] == sample_data.shape
    assert exploration_results['fraud_percentage'] == 5.0  # 50 frauds out of 1000


def test_check_data_quality(sample_config, sample_data, tmp_path):
    """Test data quality checking."""
    processor = DataProcessor(sample_config)
    
    # Save and load data
    csv_path = tmp_path / "test_data.csv"
    sample_data.to_csv(csv_path, index=False)
    processor.load_data(str(csv_path))
    
    # Check data quality
    quality_report = processor.check_data_quality()
    
    assert 'missing_values' in quality_report
    assert 'duplicate_rows' in quality_report
    assert 'infinite_values' in quality_report
    assert 'negative_amounts' in quality_report
    
    # Our sample data should have no quality issues
    assert quality_report['missing_values'] == 0
    assert quality_report['duplicate_rows'] == 0


def test_prepare_features_target(sample_config, sample_data, tmp_path):
    """Test feature and target preparation."""
    processor = DataProcessor(sample_config)
    
    # Save and load data
    csv_path = tmp_path / "test_data.csv"
    sample_data.to_csv(csv_path, index=False)
    processor.load_data(str(csv_path))
    
    # Prepare features and target
    X, y = processor.prepare_features_target()
    
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert X.shape[1] == 30  # All features except target
    assert len(y) == 1000
    assert 'Class' not in X.columns
    assert y.name == 'Class'


def test_split_data(sample_config, sample_data, tmp_path):
    """Test data splitting functionality."""
    processor = DataProcessor(sample_config)
    
    # Save and load data
    csv_path = tmp_path / "test_data.csv"
    sample_data.to_csv(csv_path, index=False)
    processor.load_data(str(csv_path))
    
    # Prepare and split data
    X, y = processor.prepare_features_target()
    X_train, X_test, y_train, y_test = processor.split_data(X, y)
    
    # Check split proportions
    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) + len(y_test) == len(y)
    assert len(X_test) / len(X) == 0.2  # test_size = 0.2
    
    # Check that stratification worked (approximate fraud ratios should be similar)
    fraud_ratio_original = y.sum() / len(y)
    fraud_ratio_train = y_train.sum() / len(y_train)
    fraud_ratio_test = y_test.sum() / len(y_test)
    
    assert abs(fraud_ratio_train - fraud_ratio_original) < 0.02
    assert abs(fraud_ratio_test - fraud_ratio_original) < 0.05  # More tolerance for smaller test set


def test_balance_data_undersampling(sample_config, sample_data, tmp_path):
    """Test data balancing with undersampling."""
    processor = DataProcessor(sample_config)
    
    # Save and load data
    csv_path = tmp_path / "test_data.csv"
    sample_data.to_csv(csv_path, index=False)
    processor.load_data(str(csv_path))
    
    # Prepare features and target
    X, y = processor.prepare_features_target()
    
    # Balance data
    X_balanced, y_balanced = processor.balance_data(X, y)
    
    # Check that classes are balanced
    value_counts = pd.Series(y_balanced).value_counts()
    assert len(value_counts) == 2
    assert value_counts[0] == value_counts[1]  # Equal counts
    
    # Should have fewer samples than original (undersampling)
    assert len(y_balanced) < len(y)


def test_process_pipeline(sample_config, sample_data, tmp_path):
    """Test complete data processing pipeline."""
    processor = DataProcessor(sample_config)
    
    # Save sample data
    csv_path = tmp_path / "test_data.csv"
    sample_data.to_csv(csv_path, index=False)
    
    # Run complete pipeline
    X_train, X_test, y_train, y_test = processor.process_pipeline(str(csv_path))
    
    # Verify outputs
    assert isinstance(X_train, pd.DataFrame)
    assert isinstance(X_test, pd.DataFrame)
    assert isinstance(y_train, pd.Series)
    assert isinstance(y_test, pd.Series)
    
    # Check that data is balanced (due to undersampling)
    fraud_ratio = y_train.sum() / len(y_train)
    assert abs(fraud_ratio - 0.5) < 0.1  # Should be approximately 50% fraud
    
    # Verify no data leakage
    train_indices = set(X_train.index)
    test_indices = set(X_test.index)
    assert len(train_indices.intersection(test_indices)) == 0


def test_invalid_config():
    """Test behavior with invalid configuration."""
    invalid_config = {
        'data': {
            'target_column': 'NonexistentColumn'
        }
    }
    
    processor = DataProcessor(invalid_config)
    
    # This should raise an error when trying to prepare features
    sample_data = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
    
    with pytest.raises(KeyError):
        processor.data = sample_data
        processor.prepare_features_target()


def test_empty_data():
    """Test behavior with empty data."""
    config = {
        'data': {
            'target_column': 'Class',
            'feature_columns': 'auto'
        }
    }
    
    processor = DataProcessor(config)
    
    # Empty dataframe should raise appropriate error
    with pytest.raises(ValueError):
        processor.explore_data()


if __name__ == "__main__":
    pytest.main([__file__])