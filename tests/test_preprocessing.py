"""
Test Data Preprocessing Module
=============================

Tests for data preprocessing functionality.
"""

import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from src.data_preprocessing import DataPreprocessor


class TestDataPreprocessor(unittest.TestCase):
    """Test data preprocessing functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = DataPreprocessor()
    
    def test_clean_vietnamese_text(self):
        """Test Vietnamese text cleaning."""
        # Test normal text
        text = "Xin chào! Tôi là sinh viên PTIT."
        cleaned = self.preprocessor.clean_vietnamese_text(text)
        expected = "xin chào tôi là sinh viên ptit"
        self.assertEqual(cleaned, expected)
        
        # Test text with numbers
        text = "Năm 2024 là năm tốt!"
        cleaned = self.preprocessor.clean_vietnamese_text(text)
        expected = "năm là năm tốt"
        self.assertEqual(cleaned, expected)
        
        # Test empty/None input
        self.assertEqual(self.preprocessor.clean_vietnamese_text(None), "")
        self.assertEqual(self.preprocessor.clean_vietnamese_text(""), "")
        
        # Test text with special characters
        text = "Email: test@ptit.edu.vn & phone: 0123-456-789"
        cleaned = self.preprocessor.clean_vietnamese_text(text)
        expected = "email test ptit edu vn phone"
        self.assertEqual(cleaned, expected)
    
    def test_combine_text_columns(self):
        """Test text column combination."""
        df = pd.DataFrame({
            'col1': ['Xin chào', 'Tôi là'],
            'col2': ['mọi người', 'sinh viên'],
            'col3': ['PTIT', 'PTIT']
        })
        
        combined = self.preprocessor.combine_text_columns(df, ['col1', 'col2'])
        expected = pd.Series(['Xin chào mọi người', 'Tôi là sinh viên'])
        
        pd.testing.assert_series_equal(combined, expected)
    
    def test_get_data_statistics(self):
        """Test data statistics calculation."""
        texts = np.array([
            "Đây là văn bản tiếng Việt",
            "Văn bản này dài hơn một chút và có nhiều từ hơn",
            "Ngắn"
        ])
        
        stats = self.preprocessor.get_data_statistics(texts)
        
        # Check basic stats
        self.assertEqual(stats['total_samples'], 3)
        self.assertGreater(stats['avg_text_length'], 0)
        self.assertGreater(stats['avg_word_count'], 0)
        self.assertGreater(stats['unique_words'], 0)
        
        # Check that all required keys are present
        required_keys = [
            'total_samples', 'avg_text_length', 'std_text_length',
            'min_text_length', 'max_text_length', 'avg_word_count',
            'std_word_count', 'min_word_count', 'max_word_count',
            'total_words', 'unique_words', 'vocabulary_diversity'
        ]
        
        for key in required_keys:
            self.assertIn(key, stats)


class TestDataProcessingIntegration(unittest.TestCase):
    """Integration tests for data processing pipeline."""
    
    @patch('src.data_preprocessing.pd.read_csv')
    def test_load_preprocessed_data_pipeline(self, mock_read_csv):
        """Test the complete data loading pipeline with mock data."""
        
        # Create mock DataFrame
        mock_df = pd.DataFrame({
            'Dữ Liệu ': ['Thông tin 1', 'Thông tin 2', 'Thông tin 3'],
            'Câu Trả Lời': ['Trả lời 1', 'Trả lời 2', 'Trả lời 3'],
            'Nhãn ': ['Loại A', 'Loại B', 'Loại A']
        })
        
        mock_read_csv.return_value = mock_df
        
        # This would test the full pipeline if we had proper dependency injection
        # For now, we'll test individual components
        preprocessor = DataPreprocessor()
        
        # Test that the preprocessor can handle the mock data structure
        combined = preprocessor.combine_text_columns(
            mock_df, ['Dữ Liệu ', 'Câu Trả Lời']
        )
        
        self.assertEqual(len(combined), 3)
        self.assertIn('Thông tin 1 Trả lời 1', combined.iloc[0])


if __name__ == '__main__':
    unittest.main()
