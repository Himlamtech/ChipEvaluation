# PTIT Text Classification Experiment

**Comprehensive Vietnamese Text Classification Model Comparison**

A professional research project comparing different machine learning approaches for Vietnamese chatbot text classification.

## 🎯 Overview

This project implements and compares 4 different text classification approaches:

- **SVM**: Support Vector Machine with TF-IDF features
- **LSTM**: Deep learning with sequential modeling
- **BERT**: Multilingual transformer model
- **PhoBERT**: Vietnamese-optimized transformer model

## 🚀 Features

- **Professional Project Structure**: Modular, maintainable code
- **Comprehensive Evaluation**: Hold-out validation + 10-fold cross-validation
- **Multiple Model Types**: Classical ML, Deep Learning, Pre-trained Models
- **Vietnamese Language Support**: Optimized preprocessing for Vietnamese text
- **Rich Reporting**: HTML reports, visualizations, detailed metrics
- **Automated Logging**: Complete experiment tracking
- **UV Package Management**: Modern Python dependency management

## 📁 Project Structure

```
PTITChatbot/
├── pyproject.toml          # UV configuration & dependencies
├── README.md               # Project documentation
├── .gitignore             # Git ignore rules
├── data/
│   └── Data.csv           # Vietnamese chatbot dataset
├── docs/
│   └── Requirements.md    # Original project requirements
├── src/                   # Main source code
│   ├── __init__.py
│   ├── config.py          # Centralized configuration
│   ├── data_preprocessing.py  # Data loading & preprocessing
│   ├── evaluation.py      # Model evaluation framework
│   ├── export.py          # Results export & logging
│   ├── main.py            # Main experiment orchestrator
│   └── models/            # Model implementations
│       ├── __init__.py
│       ├── svm_model.py       # SVM with TF-IDF
│       ├── lstm_model.py      # LSTM neural network
│       ├── bert_model.py      # Multilingual BERT
│       └── phobert_model.py   # Vietnamese PhoBERT
├── tests/                 # Unit tests & test utilities
│   ├── __init__.py
│   ├── conftest.py        # Pytest configuration
│   ├── test_config.py     # Configuration tests
│   └── test_preprocessing.py  # Preprocessing tests
├── results/               # Experiment outputs (generated)
├── logs/                  # Execution logs (generated)
├── models/                # Saved model files (generated)
└── venv/                  # Virtual environment
```

## 🛠️ Installation

### Prerequisites

- Python 3.9+
- UV package manager

### Setup

1. **Clone the repository**
   ```bash
   cd PTITChatbot
   ```

2. **Install UV** (if not already installed)
   ```bash
   pip install uv
   ```

3. **Create virtual environment and install dependencies**
   ```bash
   uv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   uv pip install -e .
   ```

## 🔧 Configuration

The project uses a centralized configuration system in `src/config.py`:

- **Data paths and processing parameters**
- **Model hyperparameters for each algorithm**
- **Evaluation settings (test split, CV folds)**
- **Logging and export configurations**

## 📊 Usage

### Quick Start

```bash
# Activate virtual environment
source venv/bin/activate

# Run complete experiment (all 4 models)
python -m src.main

# Quick run (SVM + LSTM only)
python -m src.main --quick

# Run specific models
python -m src.main --models SVM BERT

# Custom experiment name
python -m src.main --name my_experiment_v1
```

### Advanced Usage

```python
from src.main import run_experiment

# Programmatic usage
results = run_experiment(
    models_to_run=['SVM', 'LSTM'],
    experiment_name='quick_test'
)

# Access results
print(f"Best model: {results['best_model']}")
print(f"Best F1-Score: {results['best_score']}")
```

### Development & Testing

```bash
# Run tests
python -m pytest tests/

# Run specific test
python -m pytest tests/test_config.py

# Run with coverage
python -m pytest tests/ --cov=src
```

## 🎯 Model Details

### 1. SVM (Support Vector Machine)
- **Features**: TF-IDF vectorization with n-grams
- **Advantages**: Fast, interpretable, proven for text
- **Best for**: Baseline comparison, production deployment

### 2. LSTM (Long Short-Term Memory)
- **Features**: Sequential modeling with word embeddings
- **Advantages**: Captures text patterns, handles sequences
- **Best for**: Understanding context dependencies

### 3. BERT (Multilingual)
- **Features**: Pre-trained transformer, cross-lingual
- **Advantages**: State-of-the-art performance, rich representations
- **Best for**: High accuracy when fine-tuned

### 4. PhoBERT (Vietnamese BERT)
- **Features**: Vietnamese-specific pre-training
- **Advantages**: Optimized for Vietnamese language
- **Best for**: Vietnamese text understanding

## 📈 Evaluation Methodology

### Hold-out Validation (70/30 split)
- Training: 70% of data
- Testing: 30% of data
- Stratified sampling to maintain class distribution

### 10-fold Cross Validation
- Stratified k-fold for robust evaluation
- Mean and standard deviation of metrics
- Statistical significance testing

### Metrics
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy
- **Recall**: True positive detection rate
- **F1-Score**: Harmonic mean of precision and recall
- **Per-class metrics**: Detailed class-wise performance

## 📊 Results Format

### Automatic Outputs
- **HTML Report**: Comprehensive experiment report
- **CSV/Excel**: Model comparison tables
- **JSON/Pickle**: Raw results for further analysis
- **Visualizations**: Confusion matrices, performance charts
- **Logs**: Detailed execution logs

### Example Results Structure
```
results/experiment_20241219_143022/
├── experiment_20241219_143022_report.html
├── experiment_20241219_143022_comparison.csv
├── experiment_20241219_143022_results.json
├── visualizations/
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   └── performance_summary.png
└── metadata.json
```

## 🔍 Data Requirements

### Expected Format
- **CSV file** with columns:
  - `Dữ Liệu `: Text data column 1
  - `Câu Trả Lời`: Text data column 2  
  - `Nhãn `: Target labels

### Preprocessing
- Vietnamese text cleaning
- Text combination and normalization
- Label encoding
- Train/test stratified splitting

## ⚡ Performance Considerations

- **SVM**: Fastest training and prediction
- **LSTM**: Moderate training time, fast prediction
- **BERT/PhoBERT**: Slow training, requires GPU for reasonable speed
- **Memory**: Transformers require significant memory

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🎓 Academic Usage

This project is designed for academic research and educational purposes. When using this code for research:

1. **Cite appropriately** in your academic work
2. **Follow ethical AI guidelines**
3. **Validate results** on your specific dataset
4. **Consider computational resources** for transformer models

## 📞 Support

- **Issues**: Create GitHub issues for bugs or feature requests
- **Discussions**: Use GitHub discussions for questions
- **Email**: Contact PTIT research team for academic collaboration

## 🏆 Acknowledgments

- **PTIT Research Team** for project requirements and guidance
- **Hugging Face** for transformer models and tokenizers
- **scikit-learn** for classical ML implementations
- **TensorFlow/Keras** for deep learning framework
- **VinAI** for PhoBERT Vietnamese model

---

**Built with ❤️ for Vietnamese NLP research at PTIT**
