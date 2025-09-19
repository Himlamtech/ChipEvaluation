"""
Configuration Management
=======================

Central configuration for the text classification experiment.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Config:
    """Main configuration class for the experiment."""
    
    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    RESULTS_DIR: Path = PROJECT_ROOT / "results"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"
    MODELS_DIR: Path = PROJECT_ROOT / "models"
    
    # Data configuration
    DATA_FILE: str = "data/Data.csv"
    TEXT_COLUMNS: List[str] = None  # Will be set in __post_init__
    LABEL_COLUMN: str = "Nhãn "
    
    # Model configurations
    MODELS_TO_EVALUATE: List[str] = None  # Will be set in __post_init__
    
    # SVM Configuration
    SVM_CONFIG: Dict = None
    
    # LSTM Configuration  
    LSTM_CONFIG: Dict = None
    
    # BERT Configuration
    BERT_CONFIG: Dict = None
    
    # PhoBERT Configuration
    PHOBERT_CONFIG: Dict = None
    
    # Evaluation configuration
    TEST_SIZE: float = 0.3
    CV_FOLDS: int = 10
    RANDOM_STATE: int = 42
    
    # Training configuration
    BATCH_SIZE: int = 32
    MAX_EPOCHS: int = 10
    EARLY_STOPPING_PATIENCE: int = 3
    
    # Logging configuration
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    def __post_init__(self):
        """Initialize default configurations after dataclass creation."""
        
        # Text columns to combine
        if self.TEXT_COLUMNS is None:
            self.TEXT_COLUMNS = ["Dữ Liệu ", "Câu Trả Lời"]
        
        # Models to evaluate
        if self.MODELS_TO_EVALUATE is None:
            self.MODELS_TO_EVALUATE = ["SVM", "LSTM", "BERT", "PhoBERT"]
        
        # SVM Configuration
        if self.SVM_CONFIG is None:
            self.SVM_CONFIG = {
                "kernel": "linear",
                "random_state": self.RANDOM_STATE,
                "max_features": 10000,
                "ngram_range": (1, 2),
                "min_df": 2,
                "max_df": 0.95
            }
        
        # LSTM Configuration
        if self.LSTM_CONFIG is None:
            self.LSTM_CONFIG = {
                "vocab_size": 10000,
                "embedding_dim": 128,
                "lstm_units": 64,
                "dense_units": 32,
                "dropout_rate": 0.3,
                "recurrent_dropout_rate": 0.3,
                "max_sequence_length": 200,
                "epochs": self.MAX_EPOCHS,
                "batch_size": self.BATCH_SIZE,
                "validation_split": 0.1
            }
        
        # BERT Configuration
        if self.BERT_CONFIG is None:
            self.BERT_CONFIG = {
                "model_name": "bert-base-multilingual-cased",
                "max_length": 512,
                "learning_rate": 2e-5,
                "epochs": 3,
                "batch_size": 16,
                "warmup_steps": 500
            }
        
        # PhoBERT Configuration
        if self.PHOBERT_CONFIG is None:
            self.PHOBERT_CONFIG = {
                "model_name": "vinai/phobert-base",
                "max_length": 256,
                "learning_rate": 2e-5,
                "epochs": 3,
                "batch_size": 16,
                "warmup_steps": 500
            }
        
        # Create directories if they don't exist
        self._create_directories()
    
    def _create_directories(self):
        """Create necessary directories for the project."""
        for directory in [self.RESULTS_DIR, self.LOGS_DIR, self.MODELS_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_data_path(self) -> Path:
        """Get the full path to the data file."""
        return self.PROJECT_ROOT / self.DATA_FILE
    
    def get_results_path(self, filename: str) -> Path:
        """Get path for results file."""
        return self.RESULTS_DIR / filename
    
    def get_logs_path(self, filename: str) -> Path:
        """Get path for log file."""
        return self.LOGS_DIR / filename
    
    def get_model_path(self, model_name: str, filename: str) -> Path:
        """Get path for saved model."""
        model_dir = self.MODELS_DIR / model_name.lower()
        model_dir.mkdir(parents=True, exist_ok=True)
        return model_dir / filename


# Global configuration instance
config = Config()
