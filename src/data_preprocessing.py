"""
Data Preprocessing Module
========================

Handles data loading, cleaning, and preprocessing for Vietnamese text classification.
"""

import pandas as pd
import numpy as np
import re
import logging
from typing import Tuple, List, Optional
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from .config import config

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Data preprocessing pipeline for Vietnamese text classification."""
    
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.classes_ = None
        self.num_classes = None
        
    def clean_vietnamese_text(self, text: str) -> str:
        """
        Clean Vietnamese text for processing.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if pd.isna(text):
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove special characters, keep letters, numbers, and spaces
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Remove numbers (optional - comment out if you want to keep numbers)
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def combine_text_columns(self, df: pd.DataFrame, 
                           columns: List[str]) -> pd.Series:
        """
        Combine multiple text columns into a single text column.
        
        Args:
            df: Input dataframe
            columns: List of column names to combine
            
        Returns:
            Combined text series
        """
        combined_texts = []
        
        for _, row in df.iterrows():
            combined_text = " ".join([
                str(row[col]) if pd.notna(row[col]) else ""
                for col in columns
            ])
            combined_texts.append(combined_text)
        
        return pd.Series(combined_texts)
    
    def load_and_preprocess_data(self) -> Tuple[np.ndarray, np.ndarray, 
                                              np.ndarray, LabelEncoder]:
        """
        Load and preprocess the dataset.
        
        Returns:
            Tuple of (texts, labels, label_encoded, label_encoder)
        """
        logger.info("Loading dataset...")
        
        # Load data
        data_path = config.get_data_path()
        df = pd.read_csv(data_path)
        
        logger.info(f"Loaded dataset with shape: {df.shape}")
        logger.info(f"Columns: {df.columns.tolist()}")
        
        # Combine text columns
        logger.info(f"Combining text columns: {config.TEXT_COLUMNS}")
        df['combined_text'] = self.combine_text_columns(df, config.TEXT_COLUMNS)
        
        # Clean text
        logger.info("Cleaning text...")
        df['processed_text'] = df['combined_text'].apply(self.clean_vietnamese_text)
        
        # Remove empty texts and missing labels
        initial_size = len(df)
        df = df[df['processed_text'].str.len() > 0]
        df = df.dropna(subset=[config.LABEL_COLUMN])
        
        logger.info(f"Removed {initial_size - len(df)} samples with empty text or missing labels")
        logger.info(f"Final dataset size: {len(df)}")
        
        # Analyze label distribution
        label_counts = df[config.LABEL_COLUMN].value_counts()
        logger.info("Label distribution:")
        for label, count in label_counts.items():
            logger.info(f"  {label}: {count} ({count/len(df)*100:.1f}%)")
        
        # Encode labels
        labels = df[config.LABEL_COLUMN].values
        labels_encoded = self.label_encoder.fit_transform(labels)
        
        self.classes_ = self.label_encoder.classes_
        self.num_classes = len(self.classes_)
        
        logger.info(f"Number of classes: {self.num_classes}")
        logger.info(f"Classes: {list(self.classes_)}")
        
        texts = df['processed_text'].values
        
        return texts, labels, labels_encoded, self.label_encoder
    
    def train_test_split_data(self, texts: np.ndarray, 
                            labels_encoded: np.ndarray) -> Tuple[np.ndarray, ...]:
        """
        Split data into train and test sets.
        
        Args:
            texts: Processed text array
            labels_encoded: Encoded labels array
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info(f"Splitting data with test_size={config.TEST_SIZE}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels_encoded,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=labels_encoded
        )
        
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Test samples: {len(X_test)}")
        
        # Check class distribution in splits
        train_dist = pd.Series(y_train).value_counts().sort_index()
        test_dist = pd.Series(y_test).value_counts().sort_index()
        
        logger.info("Class distribution in train/test splits:")
        for i, class_name in enumerate(self.classes_):
            train_count = train_dist.get(i, 0)
            test_count = test_dist.get(i, 0)
            logger.info(f"  {class_name}: Train={train_count}, Test={test_count}")
        
        return X_train, X_test, y_train, y_test
    
    def get_data_statistics(self, texts: np.ndarray) -> dict:
        """
        Calculate basic statistics about the text data.
        
        Args:
            texts: Array of text strings
            
        Returns:
            Dictionary with statistics
        """
        text_lengths = [len(text) for text in texts]
        word_counts = [len(text.split()) for text in texts]
        
        # Vocabulary analysis
        all_words = []
        for text in texts:
            all_words.extend(text.split())
        
        unique_words = set(all_words)
        
        stats = {
            'total_samples': len(texts),
            'avg_text_length': np.mean(text_lengths),
            'std_text_length': np.std(text_lengths),
            'min_text_length': np.min(text_lengths),
            'max_text_length': np.max(text_lengths),
            'avg_word_count': np.mean(word_counts),
            'std_word_count': np.std(word_counts),
            'min_word_count': np.min(word_counts),
            'max_word_count': np.max(word_counts),
            'total_words': len(all_words),
            'unique_words': len(unique_words),
            'vocabulary_diversity': len(unique_words) / len(all_words)
        }
        
        logger.info("Data Statistics:")
        for key, value in stats.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.2f}")
            else:
                logger.info(f"  {key}: {value}")
        
        return stats


def load_preprocessed_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                    np.ndarray, LabelEncoder, dict]:
    """
    Convenience function to load and preprocess data in one call.
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, label_encoder, stats)
    """
    preprocessor = DataPreprocessor()
    
    # Load and preprocess
    texts, labels, labels_encoded, label_encoder = preprocessor.load_and_preprocess_data()
    
    # Calculate statistics
    stats = preprocessor.get_data_statistics(texts)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.train_test_split_data(
        texts, labels_encoded
    )
    
    return X_train, X_test, y_train, y_test, label_encoder, stats
