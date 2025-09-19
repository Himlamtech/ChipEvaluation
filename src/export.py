"""
Export Module
============

Handles result export, logging setup, and data persistence.
Provides comprehensive logging and result storage capabilities.
"""

import os
import json
import pickle
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import matplotlib.pyplot as plt
import seaborn as sns

from .config import config

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy arrays and types."""
    
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


class ExperimentLogger:
    """
    Comprehensive experiment logging and result export system.
    
    Features:
    - Structured logging setup
    - Result serialization (JSON, pickle, CSV)
    - Automated report generation
    - Visualization export
    - Experiment metadata tracking
    """
    
    def __init__(self, experiment_name: Optional[str] = None):
        self.experiment_name = experiment_name or f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_dir = config.RESULTS_DIR / self.experiment_name
        self.logs_dir = config.LOGS_DIR / self.experiment_name
        
        # Create experiment directories
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
        # Experiment metadata
        self.metadata = {
            'experiment_name': self.experiment_name,
            'start_time': datetime.now().isoformat(),
            'config': self._serialize_config(),
            'results': {},
            'status': 'running'
        }
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initialized experiment: {self.experiment_name}")
    
    def setup_logging(self):
        """Setup comprehensive logging configuration."""
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
        )
        simple_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
        
        # Create handlers
        log_file = self.logs_dir / f"{self.experiment_name}.log"
        
        # File handler for detailed logs
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        
        # Console handler for important messages
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, config.LOG_LEVEL))
        console_handler.setFormatter(simple_formatter)
        
        # Error file handler
        error_file = self.logs_dir / f"{self.experiment_name}_errors.log"
        error_handler = logging.FileHandler(error_file)
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(detailed_formatter)
        
        # Setup root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG)
        
        # Clear existing handlers to avoid duplicates
        root_logger.handlers.clear()
        
        # Add handlers
        root_logger.addHandler(file_handler)
        root_logger.addHandler(console_handler)
        root_logger.addHandler(error_handler)
        
        # Log setup completion
        logger = logging.getLogger(__name__)
        logger.info(f"Logging setup completed for experiment: {self.experiment_name}")
        logger.info(f"Log files location: {self.logs_dir}")
    
    def _serialize_config(self) -> Dict[str, Any]:
        """Serialize configuration for storage."""
        serializable_config = {}
        
        for attr_name in dir(config):
            if not attr_name.startswith('_'):
                attr_value = getattr(config, attr_name)
                
                if isinstance(attr_value, (str, int, float, bool, list, dict)):
                    serializable_config[attr_name] = attr_value
                elif isinstance(attr_value, Path):
                    serializable_config[attr_name] = str(attr_value)
                elif hasattr(attr_value, '__dict__'):
                    # For complex objects, try to serialize their dict
                    try:
                        serializable_config[attr_name] = attr_value.__dict__
                    except:
                        serializable_config[attr_name] = str(attr_value)
                else:
                    serializable_config[attr_name] = str(attr_value)
        
        return serializable_config
    
    def log_data_info(self, data_stats: Dict[str, Any]):
        """Log dataset information."""
        self.logger.info("=== DATASET INFORMATION ===")
        
        for key, value in data_stats.items():
            if isinstance(value, float):
                self.logger.info(f"{key}: {value:.2f}")
            else:
                self.logger.info(f"{key}: {value}")
        
        # Save data stats
        self.metadata['data_stats'] = data_stats
        self.save_metadata()
    
    def log_model_start(self, model_name: str):
        """Log start of model training/evaluation."""
        self.logger.info(f"="*60)
        self.logger.info(f"STARTING MODEL: {model_name}")
        self.logger.info(f"="*60)
        
        if 'models' not in self.metadata:
            self.metadata['models'] = {}
        
        self.metadata['models'][model_name] = {
            'start_time': datetime.now().isoformat(),
            'status': 'running'
        }
        self.save_metadata()
    
    def log_model_completion(self, model_name: str, results: Dict[str, Any]):
        """Log completion of model training/evaluation."""
        self.logger.info(f"COMPLETED MODEL: {model_name}")
        
        if 'eval_metrics' in results and 'error' not in results:
            metrics = results['eval_metrics']
            self.logger.info(f"Results - Accuracy: {metrics['accuracy']:.4f}, "
                           f"F1: {metrics['f1_macro']:.4f}")
        elif 'error' in results:
            self.logger.error(f"Model {model_name} failed: {results['error']}")
        
        # Update metadata
        if 'models' in self.metadata and model_name in self.metadata['models']:
            self.metadata['models'][model_name].update({
                'end_time': datetime.now().isoformat(),
                'status': 'completed' if 'error' not in results else 'failed',
                'results': results
            })
        
        self.save_metadata()
    
    def save_results(self, results: Dict[str, Any], filename: Optional[str] = None):
        """
        Save experiment results in multiple formats.
        
        Args:
            results: Results dictionary to save
            filename: Optional custom filename (without extension)
        """
        if filename is None:
            filename = f"{self.experiment_name}_results"
        
        self.logger.info(f"Saving results to {self.experiment_dir}")
        
        # Save as JSON
        json_path = self.experiment_dir / f"{filename}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        
        # Save as pickle (for complex objects)
        pickle_path = self.experiment_dir / f"{filename}.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump(results, f)
        
        self.logger.info(f"Results saved to {json_path} and {pickle_path}")
        
        # Update metadata
        self.metadata['results'][filename] = {
            'json_path': str(json_path),
            'pickle_path': str(pickle_path),
            'save_time': datetime.now().isoformat()
        }
        self.save_metadata()
    
    def save_comparison_table(self, comparison_df: pd.DataFrame, 
                            filename: Optional[str] = None):
        """Save model comparison table."""
        if filename is None:
            filename = f"{self.experiment_name}_comparison"
        
        # Save as CSV
        csv_path = self.experiment_dir / f"{filename}.csv"
        comparison_df.to_csv(csv_path, index=False, encoding='utf-8')
        
        # Save as Excel
        excel_path = self.experiment_dir / f"{filename}.xlsx"
        comparison_df.to_excel(excel_path, index=False)
        
        # Save as formatted HTML
        html_path = self.experiment_dir / f"{filename}.html"
        html_table = comparison_df.to_html(index=False, classes='table table-striped')
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{self.experiment_name} - Model Comparison</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <div class="container mt-4">
                <h1>{self.experiment_name}</h1>
                <h2>Model Comparison Results</h2>
                <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                {html_table}
            </div>
        </body>
        </html>
        """
        
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"Comparison table saved in multiple formats:")
        self.logger.info(f"  CSV: {csv_path}")
        self.logger.info(f"  Excel: {excel_path}")
        self.logger.info(f"  HTML: {html_path}")
    
    def save_visualizations(self, confusion_matrices: Dict[str, np.ndarray],
                          comparison_df: pd.DataFrame):
        """Save all visualizations."""
        viz_dir = self.experiment_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # Save confusion matrices
        if confusion_matrices:
            self._save_confusion_matrices(confusion_matrices, viz_dir)
        
        # Save comparison charts
        self._save_comparison_charts(comparison_df, viz_dir)
        
        self.logger.info(f"Visualizations saved to {viz_dir}")
    
    def _save_confusion_matrices(self, confusion_matrices: Dict[str, np.ndarray],
                               viz_dir: Path):
        """Save confusion matrix plots."""
        
        n_models = len(confusion_matrices)
        if n_models == 0:
            return
        
        # Create subplot layout
        cols = 2
        rows = (n_models + 1) // 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(12, 6*rows))
        if n_models == 1:
            axes = [axes]
        elif rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, (model_name, cm) in enumerate(confusion_matrices.items()):
            if idx >= len(axes):
                break
                
            ax = axes[idx]
            
            # Normalize confusion matrix
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            # Create heatmap
            sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', ax=ax)
            ax.set_title(f'{model_name} - Confusion Matrix')
            ax.set_xlabel('Predicted Label')
            ax.set_ylabel('True Label')
        
        # Hide empty subplots
        for idx in range(len(confusion_matrices), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot
        cm_path = viz_dir / "confusion_matrices.png"
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save individual confusion matrices
        for model_name, cm in confusion_matrices.items():
            fig, ax = plt.subplots(figsize=(8, 6))
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', ax=ax)
            ax.set_title(f'{model_name} - Confusion Matrix')
            ax.set_xlabel('Predicted Label')
            ax.set_ylabel('True Label')
            
            individual_path = viz_dir / f"confusion_matrix_{model_name.lower()}.png"
            plt.savefig(individual_path, dpi=300, bbox_inches='tight')
            plt.close()
    
    def _save_comparison_charts(self, comparison_df: pd.DataFrame, viz_dir: Path):
        """Save model comparison charts."""
        
        # Filter successful models
        success_df = comparison_df[comparison_df['Status'] == 'Success'].copy()
        
        if len(success_df) == 0:
            self.logger.warning("No successful models to plot")
            return
        
        # Convert string metrics to float for plotting
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        for metric in metrics_to_plot:
            if metric in success_df.columns:
                success_df[metric] = pd.to_numeric(success_df[metric], errors='coerce')
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        colors = ['skyblue', 'lightgreen', 'lightcoral', 'lightyellow']
        
        for idx, metric in enumerate(metrics_to_plot):
            if metric not in success_df.columns:
                continue
                
            ax = axes[idx]
            
            bars = ax.bar(success_df['Model'], success_df[metric], 
                         color=colors[:len(success_df)])
            
            ax.set_title(f'{metric} Comparison')
            ax.set_ylabel(metric)
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                if not pd.isna(height):
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom')
            
            # Rotate x-axis labels
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # Save plot
        comparison_path = viz_dir / "model_comparison.png"
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create performance summary chart
        if len(success_df) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            x = np.arange(len(success_df))
            width = 0.2
            
            for idx, metric in enumerate(metrics_to_plot):
                if metric in success_df.columns:
                    ax.bar(x + idx*width, success_df[metric], width, 
                          label=metric, alpha=0.8)
            
            ax.set_xlabel('Models')
            ax.set_ylabel('Score')
            ax.set_title('Model Performance Summary')
            ax.set_xticks(x + width * 1.5)
            ax.set_xticklabels(success_df['Model'], rotation=45)
            ax.legend()
            ax.set_ylim(0, 1)
            
            plt.tight_layout()
            
            summary_path = viz_dir / "performance_summary.png"
            plt.savefig(summary_path, dpi=300, bbox_inches='tight')
            plt.close()
    
    def generate_html_report(self, comparison_df: pd.DataFrame, 
                           detailed_report: str) -> str:
        """Generate comprehensive HTML report."""
        
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>{self.experiment_name} - Experiment Report</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
            <style>
                .metric-card {{ margin-bottom: 20px; }}
                .confusion-matrix {{ max-width: 500px; margin: 20px auto; }}
                pre {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <nav class="navbar navbar-dark bg-dark">
                <div class="container">
                    <span class="navbar-brand">PTIT Text Classification Experiment</span>
                </div>
            </nav>
            
            <div class="container mt-4">
                <div class="row">
                    <div class="col-12">
                        <h1>{self.experiment_name}</h1>
                        <p class="lead">Comprehensive Text Classification Model Comparison</p>
                        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                    </div>
                </div>
                
                <div class="row mt-4">
                    <div class="col-12">
                        <h2>Experiment Summary</h2>
                        <div class="row">
                            <div class="col-md-3">
                                <div class="card metric-card">
                                    <div class="card-body text-center">
                                        <h5 class="card-title">Models Evaluated</h5>
                                        <h3 class="text-primary">{len(comparison_df)}</h3>
                                    </div>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="card metric-card">
                                    <div class="card-body text-center">
                                        <h5 class="card-title">Successful Models</h5>
                                        <h3 class="text-success">{len(comparison_df[comparison_df['Status'] == 'Success'])}</h3>
                                    </div>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="card metric-card">
                                    <div class="card-body text-center">
                                        <h5 class="card-title">Best Accuracy</h5>
                                        <h3 class="text-info">{comparison_df[comparison_df['Status'] == 'Success']['Accuracy'].max() if len(comparison_df[comparison_df['Status'] == 'Success']) > 0 else 'N/A'}</h3>
                                    </div>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="card metric-card">
                                    <div class="card-body text-center">
                                        <h5 class="card-title">Best F1-Score</h5>
                                        <h3 class="text-warning">{comparison_df[comparison_df['Status'] == 'Success']['F1-Score'].max() if len(comparison_df[comparison_df['Status'] == 'Success']) > 0 else 'N/A'}</h3>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="row mt-4">
                    <div class="col-12">
                        <h2>Model Comparison</h2>
                        <div class="table-responsive">
                            {comparison_df.to_html(index=False, classes='table table-striped table-hover')}
                        </div>
                    </div>
                </div>
                
                <div class="row mt-4">
                    <div class="col-12">
                        <h2>Visualizations</h2>
                        <div class="row">
                            <div class="col-md-6">
                                <h4>Model Performance Comparison</h4>
                                <img src="visualizations/model_comparison.png" class="img-fluid" alt="Model Comparison">
                            </div>
                            <div class="col-md-6">
                                <h4>Performance Summary</h4>
                                <img src="visualizations/performance_summary.png" class="img-fluid" alt="Performance Summary">
                            </div>
                        </div>
                        <div class="row mt-3">
                            <div class="col-12">
                                <h4>Confusion Matrices</h4>
                                <img src="visualizations/confusion_matrices.png" class="img-fluid" alt="Confusion Matrices">
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="row mt-4">
                    <div class="col-12">
                        <h2>Detailed Report</h2>
                        <pre>{detailed_report}</pre>
                    </div>
                </div>
                
                <div class="row mt-4">
                    <div class="col-12">
                        <h2>Experiment Configuration</h2>
                        <pre>{json.dumps(self.metadata['config'], indent=2, cls=NumpyEncoder)}</pre>
                    </div>
                </div>
            </div>
            
            <footer class="bg-dark text-light mt-5 py-3">
                <div class="container text-center">
                    <p>&copy; 2024 PTIT Text Classification Experiment</p>
                </div>
            </footer>
        </body>
        </html>
        """
        
        # Save HTML report
        report_path = self.experiment_dir / f"{self.experiment_name}_report.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"HTML report generated: {report_path}")
        return str(report_path)
    
    def save_metadata(self):
        """Save experiment metadata."""
        metadata_path = self.experiment_dir / "metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    
    def finalize_experiment(self, status: str = 'completed'):
        """Finalize experiment and update metadata."""
        self.metadata['status'] = status
        self.metadata['end_time'] = datetime.now().isoformat()
        
        # Calculate total duration
        start_time = datetime.fromisoformat(self.metadata['start_time'])
        end_time = datetime.fromisoformat(self.metadata['end_time'])
        duration = end_time - start_time
        self.metadata['duration_seconds'] = duration.total_seconds()
        
        self.save_metadata()
        
        self.logger.info(f"Experiment finalized with status: {status}")
        self.logger.info(f"Total duration: {duration}")
        self.logger.info(f"Results saved in: {self.experiment_dir}")
        
        return self.experiment_dir
