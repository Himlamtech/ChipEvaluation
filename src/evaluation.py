"""
Evaluation Module
================

Comprehensive evaluation framework for text classification models.
Supports multiple evaluation strategies and detailed metrics reporting.
"""

import numpy as np
import pandas as pd
import logging
import time
from typing import Dict, List, Any, Optional, Tuple, Union
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelBinarizer

from .config import config
from .models import SVMClassifier, LSTMClassifier, BERTClassifier, PhoBERTClassifier

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation framework.
    
    Features:
    - Hold-out validation
    - K-fold cross validation
    - Detailed metrics calculation
    - Statistical significance testing
    - Visualization of results
    """
    
    def __init__(self, label_encoder=None):
        self.label_encoder = label_encoder
        self.results = {}
        self.confusion_matrices = {}
        self.classification_reports = {}
        
    def holdout_evaluation(self, model, model_name: str, 
                          X_train: np.ndarray, X_test: np.ndarray,
                          y_train: np.ndarray, y_test: np.ndarray,
                          num_classes: int) -> Dict[str, Any]:
        """
        Perform hold-out validation evaluation.
        
        Args:
            model: Model instance to evaluate
            model_name: Name of the model
            X_train: Training data
            X_test: Test data
            y_train: Training labels
            y_test: Test labels
            num_classes: Number of classes
            
        Returns:
            Evaluation results dictionary
        """
        logger.info(f"Starting hold-out evaluation for {model_name}")
        
        try:
            # Train model
            logger.info(f"Training {model_name}...")
            train_metrics = model.fit(X_train, y_train, num_classes)
            
            # Evaluate model
            logger.info(f"Evaluating {model_name}...")
            eval_metrics = model.evaluate(X_test, y_test)
            
            # Get predictions for additional analysis
            predictions, pred_info = model.predict(X_test)
            
            # Calculate confusion matrix
            cm = confusion_matrix(y_test, predictions)
            self.confusion_matrices[model_name] = cm
            
            # Generate classification report
            if self.label_encoder:
                target_names = self.label_encoder.classes_
            else:
                target_names = [f"Class_{i}" for i in range(num_classes)]
            
            cls_report = classification_report(
                y_test, predictions,
                target_names=target_names,
                output_dict=True
            )
            self.classification_reports[model_name] = cls_report
            
            # Combine all metrics
            results = {
                'model_name': model_name,
                'train_metrics': train_metrics,
                'eval_metrics': eval_metrics,
                'confusion_matrix': cm,
                'classification_report': cls_report,
                'predictions': predictions,
                'true_labels': y_test
            }
            
            # Store results
            self.results[f"{model_name}_holdout"] = results
            
            logger.info(f"{model_name} hold-out evaluation completed")
            logger.info(f"Accuracy: {eval_metrics['accuracy']:.4f}, F1: {eval_metrics['f1_macro']:.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            return {
                'model_name': model_name,
                'error': str(e),
                'status': 'failed'
            }
    
    def cross_validation_evaluation(self, model_class, model_name: str,
                                  X: np.ndarray, y: np.ndarray,
                                  cv_folds: int = None) -> Dict[str, Any]:
        """
        Perform k-fold cross validation evaluation.
        
        Args:
            model_class: Model class (not instance)
            model_name: Name of the model
            X: All data
            y: All labels
            cv_folds: Number of CV folds
            
        Returns:
            Cross validation results
        """
        if cv_folds is None:
            cv_folds = config.CV_FOLDS
        
        logger.info(f"Starting {cv_folds}-fold cross validation for {model_name}")
        
        try:
            # Only perform CV for models that support it efficiently
            if model_name in ['SVM']:
                return self._sklearn_cross_validation(model_class, model_name, X, y, cv_folds)
            else:
                logger.info(f"Cross validation for {model_name} is computationally expensive, skipping...")
                return {
                    'model_name': model_name,
                    'cv_type': 'skipped',
                    'reason': 'Computationally expensive for neural models',
                    'recommendation': 'Use hold-out validation results'
                }
                
        except Exception as e:
            logger.error(f"Error in cross validation for {model_name}: {e}")
            return {
                'model_name': model_name,
                'error': str(e),
                'status': 'failed'
            }
    
    def _sklearn_cross_validation(self, model_class, model_name: str,
                                 X: np.ndarray, y: np.ndarray,
                                 cv_folds: int) -> Dict[str, Any]:
        """Perform cross validation for sklearn-compatible models."""
        
        # Initialize model for CV
        if model_name == 'SVM':
            model_instance = model_class()
            # We need to prepare the model for sklearn CV
            
            # Vectorize all data first
            model_instance._init_vectorizer()
            X_vectorized = model_instance.vectorizer.fit_transform(X)
            sklearn_model = model_instance.model
            
        else:
            raise ValueError(f"CV not implemented for {model_name}")
        
        # Set up stratified k-fold
        skf = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=config.RANDOM_STATE
        )
        
        # Perform cross validation
        logger.info(f"Running {cv_folds}-fold CV...")
        
        cv_scores = {}
        scoring_metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        
        for metric in scoring_metrics:
            scores = cross_val_score(
                sklearn_model, X_vectorized, y,
                cv=skf,
                scoring=metric,
                n_jobs=-1
            )
            cv_scores[metric] = {
                'scores': scores,
                'mean': scores.mean(),
                'std': scores.std(),
                'min': scores.min(),
                'max': scores.max()
            }
        
        # Store results
        cv_results = {
            'model_name': model_name,
            'cv_folds': cv_folds,
            'cv_scores': cv_scores,
            'cv_type': 'stratified_kfold'
        }
        
        self.results[f"{model_name}_cv"] = cv_results
        
        # Log results
        logger.info(f"{model_name} CV Results:")
        for metric, scores in cv_scores.items():
            logger.info(f"  {metric}: {scores['mean']:.4f} (±{scores['std']:.4f})")
        
        return cv_results
    
    def compare_models(self, holdout_results: Dict[str, Dict], 
                      cv_results: Optional[Dict[str, Dict]] = None) -> pd.DataFrame:
        """
        Create comparison table of model results.
        
        Args:
            holdout_results: Hold-out validation results
            cv_results: Cross validation results (optional)
            
        Returns:
            Comparison DataFrame
        """
        logger.info("Creating model comparison table...")
        
        comparison_data = []
        
        for model_name, results in holdout_results.items():
            if 'error' in results:
                # Handle failed models
                comparison_data.append({
                    'Model': results['model_name'],
                    'Status': 'Failed',
                    'Error': results['error'],
                    'Accuracy': 'N/A',
                    'Precision': 'N/A',
                    'Recall': 'N/A',
                    'F1-Score': 'N/A',
                    'Training Time (s)': 'N/A',
                    'Prediction Time (s)': 'N/A'
                })
            else:
                eval_metrics = results['eval_metrics']
                train_metrics = results.get('train_metrics', {})
                
                comparison_data.append({
                    'Model': results['model_name'],
                    'Status': 'Success',
                    'Accuracy': f"{eval_metrics['accuracy']:.4f}",
                    'Precision': f"{eval_metrics['precision_macro']:.4f}",
                    'Recall': f"{eval_metrics['recall_macro']:.4f}",
                    'F1-Score': f"{eval_metrics['f1_macro']:.4f}",
                    'Training Time (s)': f"{train_metrics.get('training_time', 0):.2f}",
                    'Prediction Time (s)': f"{eval_metrics.get('prediction_time', 0):.3f}",
                    'Confidence': f"{eval_metrics.get('prediction_confidence', 0):.3f}"
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Add CV results if available
        if cv_results:
            cv_data = []
            for model_name, cv_result in cv_results.items():
                if 'cv_scores' in cv_result:
                    cv_scores = cv_result['cv_scores']
                    cv_data.append({
                        'Model': cv_result['model_name'],
                        'CV_Accuracy': f"{cv_scores['accuracy']['mean']:.4f} (±{cv_scores['accuracy']['std']:.4f})",
                        'CV_F1': f"{cv_scores['f1_macro']['mean']:.4f} (±{cv_scores['f1_macro']['std']:.4f})"
                    })
                else:
                    cv_data.append({
                        'Model': cv_result['model_name'],
                        'CV_Accuracy': cv_result.get('reason', 'Not available'),
                        'CV_F1': cv_result.get('reason', 'Not available')
                    })
            
            cv_df = pd.DataFrame(cv_data)
            comparison_df = comparison_df.merge(cv_df, on='Model', how='left')
        
        return comparison_df
    
    def plot_confusion_matrices(self, save_path: Optional[str] = None):
        """Plot confusion matrices for all models."""
        if not self.confusion_matrices:
            logger.warning("No confusion matrices to plot")
            return
        
        n_models = len(self.confusion_matrices)
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for idx, (model_name, cm) in enumerate(self.confusion_matrices.items()):
            if idx >= 4:  # Only plot first 4 models
                break
                
            ax = axes[idx]
            
            # Normalize confusion matrix
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            # Plot
            sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', ax=ax)
            ax.set_title(f'{model_name} - Confusion Matrix')
            ax.set_xlabel('Predicted Label')
            ax.set_ylabel('True Label')
            
            # Add class labels if available
            if self.label_encoder:
                ax.set_xticklabels(self.label_encoder.classes_, rotation=45)
                ax.set_yticklabels(self.label_encoder.classes_, rotation=0)
        
        # Hide empty subplots
        for idx in range(n_models, 4):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrices saved to {save_path}")
        
        plt.show()
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, 
                            save_path: Optional[str] = None):
        """Plot model comparison chart."""
        
        # Filter successful models
        success_df = comparison_df[comparison_df['Status'] == 'Success'].copy()
        
        if len(success_df) == 0:
            logger.warning("No successful models to plot")
            return
        
        # Convert string metrics back to float for plotting
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        for metric in metrics_to_plot:
            success_df[metric] = success_df[metric].astype(float)
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics_to_plot):
            ax = axes[idx]
            
            bars = ax.bar(success_df['Model'], success_df[metric], 
                         color=['skyblue', 'lightgreen', 'lightcoral', 'lightyellow'][:len(success_df)])
            
            ax.set_title(f'{metric} Comparison')
            ax.set_ylabel(metric)
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom')
            
            # Rotate x-axis labels
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison chart saved to {save_path}")
        
        plt.show()
    
    def generate_detailed_report(self) -> str:
        """Generate a detailed text report of all results."""
        
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("DETAILED MODEL EVALUATION REPORT")
        report_lines.append("="*80)
        report_lines.append("")
        
        # Add configuration information
        report_lines.append("EXPERIMENT CONFIGURATION:")
        report_lines.append(f"- Test size: {config.TEST_SIZE}")
        report_lines.append(f"- Random state: {config.RANDOM_STATE}")
        report_lines.append(f"- Cross validation folds: {config.CV_FOLDS}")
        report_lines.append("")
        
        # Add results for each model
        for result_key, results in self.results.items():
            if 'holdout' in result_key:
                model_name = results['model_name']
                report_lines.append(f"MODEL: {model_name}")
                report_lines.append("-" * 50)
                
                if 'error' in results:
                    report_lines.append(f"Status: FAILED")
                    report_lines.append(f"Error: {results['error']}")
                else:
                    eval_metrics = results['eval_metrics']
                    train_metrics = results.get('train_metrics', {})
                    
                    report_lines.append(f"Status: SUCCESS")
                    report_lines.append(f"Accuracy: {eval_metrics['accuracy']:.4f}")
                    report_lines.append(f"Precision (macro): {eval_metrics['precision_macro']:.4f}")
                    report_lines.append(f"Recall (macro): {eval_metrics['recall_macro']:.4f}")
                    report_lines.append(f"F1-Score (macro): {eval_metrics['f1_macro']:.4f}")
                    report_lines.append(f"Training time: {train_metrics.get('training_time', 0):.2f}s")
                    report_lines.append(f"Prediction time: {eval_metrics.get('prediction_time', 0):.3f}s")
                    
                    # Add per-class metrics
                    if model_name in self.classification_reports:
                        report_lines.append("\nPer-class Performance:")
                        cls_report = self.classification_reports[model_name]
                        
                        for class_name, metrics in cls_report.items():
                            if isinstance(metrics, dict) and 'precision' in metrics:
                                report_lines.append(f"  {class_name}:")
                                report_lines.append(f"    Precision: {metrics['precision']:.3f}")
                                report_lines.append(f"    Recall: {metrics['recall']:.3f}")
                                report_lines.append(f"    F1-score: {metrics['f1-score']:.3f}")
                                report_lines.append(f"    Support: {metrics['support']}")
                
                report_lines.append("")
        
        return "\n".join(report_lines)
    
    def get_best_model(self, metric: str = 'f1_macro') -> Tuple[str, float]:
        """
        Determine the best performing model based on specified metric.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (best_model_name, best_score)
        """
        best_model = None
        best_score = -1
        
        for result_key, results in self.results.items():
            if 'holdout' in result_key and 'error' not in results:
                eval_metrics = results['eval_metrics']
                score = eval_metrics.get(metric, 0)
                
                if score > best_score:
                    best_score = score
                    best_model = results['model_name']
        
        return best_model, best_score
