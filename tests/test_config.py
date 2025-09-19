"""
Test Configuration Module
=========================

Tests for configuration management.
"""

import unittest
from pathlib import Path
from src.config import Config, config


class TestConfig(unittest.TestCase):
    """Test configuration functionality."""
    
    def test_config_initialization(self):
        """Test that configuration initializes properly."""
        test_config = Config()
        
        # Test basic attributes
        self.assertIsNotNone(test_config.PROJECT_ROOT)
        self.assertIsInstance(test_config.PROJECT_ROOT, Path)
        
        # Test data configuration
        self.assertEqual(test_config.DATA_FILE, "data/Data.csv")
        self.assertEqual(test_config.LABEL_COLUMN, "Nhãn ")
        
        # Test model lists
        self.assertIsNotNone(test_config.MODELS_TO_EVALUATE)
        self.assertIn('SVM', test_config.MODELS_TO_EVALUATE)
        
    def test_directory_creation(self):
        """Test that necessary directories are created."""
        test_config = Config()
        
        # Check that directories exist
        self.assertTrue(test_config.RESULTS_DIR.exists())
        self.assertTrue(test_config.LOGS_DIR.exists())
        self.assertTrue(test_config.MODELS_DIR.exists())
        
    def test_model_configurations(self):
        """Test model-specific configurations."""
        test_config = Config()
        
        # Test SVM config
        self.assertIsNotNone(test_config.SVM_CONFIG)
        self.assertEqual(test_config.SVM_CONFIG['kernel'], 'linear')
        
        # Test LSTM config
        self.assertIsNotNone(test_config.LSTM_CONFIG)
        self.assertEqual(test_config.LSTM_CONFIG['vocab_size'], 10000)
        
        # Test BERT config
        self.assertIsNotNone(test_config.BERT_CONFIG)
        self.assertEqual(test_config.BERT_CONFIG['model_name'], 'bert-base-multilingual-cased')
        
        # Test PhoBERT config
        self.assertIsNotNone(test_config.PHOBERT_CONFIG)
        self.assertEqual(test_config.PHOBERT_CONFIG['model_name'], 'vinai/phobert-base')
    
    def test_path_methods(self):
        """Test path helper methods."""
        test_config = Config()
        
        # Test data path
        data_path = test_config.get_data_path()
        self.assertIsInstance(data_path, Path)
        self.assertTrue(str(data_path).endswith('data/Data.csv'))
        
        # Test results path
        results_path = test_config.get_results_path('test.json')
        self.assertTrue(str(results_path).endswith('test.json'))
        
        # Test model path
        model_path = test_config.get_model_path('svm', 'model.pkl')
        self.assertTrue(str(model_path).endswith('svm/model.pkl'))


if __name__ == '__main__':
    unittest.main()
