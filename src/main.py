#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main Experiment Runner
=====================

Orchestrates the complete text classification experiment.
Coordinates data loading, model training, evaluation, and reporting.
"""

import sys
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

from .config import config
from .data_preprocessing import load_preprocessed_data
from .models import SVMClassifier, LSTMClassifier, BERTClassifier, PhoBERTClassifier
from .evaluation import ModelEvaluator
from .export import ExperimentLogger


def setup_experiment_logging(experiment_name: str = None) -> ExperimentLogger:
    """Setup experiment logging and create experiment logger."""
    logger_instance = ExperimentLogger(experiment_name)
    
    # Log experiment start
    logger = logging.getLogger(__name__)
    logger.info("="*80)
    logger.info("PTIT TEXT CLASSIFICATION EXPERIMENT")
    logger.info("="*80)
    logger.info(f"Experiment: {logger_instance.experiment_name}")
    logger.info(f"Models to evaluate: {config.MODELS_TO_EVALUATE}")
    logger.info(f"Data file: {config.DATA_FILE}")
    logger.info("="*80)
    
    return logger_instance


def load_and_prepare_data(experiment_logger: ExperimentLogger):
    """Load and preprocess data for the experiment."""
    logger = logging.getLogger(__name__)
    
    logger.info("LOADING AND PREPROCESSING DATA")
    logger.info("-" * 40)
    
    try:
        # Load preprocessed data
        X_train, X_test, y_train, y_test, label_encoder, stats = load_preprocessed_data()
        
        # Log data information
        experiment_logger.log_data_info(stats)
        
        logger.info("Data loading completed successfully")
        
        return X_train, X_test, y_train, y_test, label_encoder, stats
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise


def initialize_models() -> Dict[str, Any]:
    """Initialize all model instances."""
    models = {}
    
    if 'SVM' in config.MODELS_TO_EVALUATE:
        models['SVM'] = SVMClassifier()
    
    if 'LSTM' in config.MODELS_TO_EVALUATE:
        models['LSTM'] = LSTMClassifier()
    
    if 'BERT' in config.MODELS_TO_EVALUATE:
        models['BERT'] = BERTClassifier()
    
    if 'PhoBERT' in config.MODELS_TO_EVALUATE:
        models['PhoBERT'] = PhoBERTClassifier()
    
    return models


def run_holdout_evaluation(models: Dict[str, Any], 
                          X_train, X_test, y_train, y_test,
                          label_encoder, experiment_logger: ExperimentLogger) -> Dict[str, Any]:
    """Run hold-out validation for all models."""
    logger = logging.getLogger(__name__)
    
    logger.info("STARTING HOLD-OUT EVALUATION")
    logger.info("-" * 40)
    
    evaluator = ModelEvaluator(label_encoder)
    holdout_results = {}
    num_classes = len(label_encoder.classes_)
    
    for model_name, model_instance in models.items():
        try:
            experiment_logger.log_model_start(model_name)
            
            # Run evaluation
            result = evaluator.holdout_evaluation(
                model_instance, model_name,
                X_train, X_test, y_train, y_test,
                num_classes
            )
            
            holdout_results[model_name] = result
            experiment_logger.log_model_completion(model_name, result)
            
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            error_result = {
                'model_name': model_name,
                'error': str(e),
                'status': 'failed'
            }
            holdout_results[model_name] = error_result
            experiment_logger.log_model_completion(model_name, error_result)
    
    return holdout_results, evaluator


def run_cross_validation(models: Dict[str, Any], X_all, y_all,
                        experiment_logger: ExperimentLogger) -> Dict[str, Any]:
    """Run cross-validation for applicable models."""
    logger = logging.getLogger(__name__)
    
    logger.info("STARTING CROSS-VALIDATION")
    logger.info("-" * 40)
    
    evaluator = ModelEvaluator()
    cv_results = {}
    
    for model_name, model_class in models.items():
        try:
            logger.info(f"Running CV for {model_name}...")
            
            result = evaluator.cross_validation_evaluation(
                model_class.__class__, model_name, X_all, y_all
            )
            
            cv_results[model_name] = result
            
        except Exception as e:
            logger.error(f"Error in CV for {model_name}: {e}")
            cv_results[model_name] = {
                'model_name': model_name,
                'error': str(e),
                'status': 'failed'
            }
    
    return cv_results


def generate_results_and_reports(holdout_results: Dict[str, Any],
                               cv_results: Dict[str, Any],
                               evaluator: ModelEvaluator,
                               experiment_logger: ExperimentLogger):
    """Generate comprehensive results and reports."""
    logger = logging.getLogger(__name__)
    
    logger.info("GENERATING RESULTS AND REPORTS")
    logger.info("-" * 40)
    
    # Create comparison table
    comparison_df = evaluator.compare_models(holdout_results, cv_results)
    
    # Generate detailed report
    detailed_report = evaluator.generate_detailed_report()
    
    # Get best model
    best_model, best_score = evaluator.get_best_model()
    
    logger.info("EXPERIMENT SUMMARY")
    logger.info("-" * 40)
    logger.info(f"Best performing model: {best_model}")
    logger.info(f"Best F1-Score: {best_score:.4f}")
    
    # Save results
    all_results = {
        'holdout_results': holdout_results,
        'cv_results': cv_results,
        'comparison_table': comparison_df.to_dict('records'),
        'best_model': best_model,
        'best_score': best_score,
        'detailed_report': detailed_report
    }
    
    experiment_logger.save_results(all_results)
    experiment_logger.save_comparison_table(comparison_df)
    
    # Save visualizations
    experiment_logger.save_visualizations(
        evaluator.confusion_matrices,
        comparison_df
    )
    
    # Generate HTML report
    html_report_path = experiment_logger.generate_html_report(
        comparison_df, detailed_report
    )
    
    logger.info(f"HTML report generated: {html_report_path}")
    
    return comparison_df, detailed_report, best_model, best_score


def print_final_summary(comparison_df, best_model: str, best_score: float,
                       experiment_logger: ExperimentLogger):
    """Print final experiment summary."""
    logger = logging.getLogger(__name__)
    
    logger.info("="*80)
    logger.info("EXPERIMENT COMPLETED SUCCESSFULLY!")
    logger.info("="*80)
    
    # Print comparison table
    logger.info("MODEL COMPARISON RESULTS:")
    logger.info(comparison_df.to_string(index=False))
    
    logger.info("")
    logger.info("FINAL RECOMMENDATION:")
    logger.info(f"🏆 Best Model: {best_model}")
    logger.info(f"🎯 F1-Score: {best_score:.4f}")
    
    # Model-specific insights
    if best_model == 'SVM':
        logger.info("💡 SVM is fast and reliable for production deployment")
    elif best_model == 'LSTM':
        logger.info("💡 LSTM captures sequential patterns well")
    elif best_model == 'BERT':
        logger.info("💡 BERT provides state-of-the-art multilingual performance")
    elif best_model == 'PhoBERT':
        logger.info("💡 PhoBERT is optimized for Vietnamese text understanding")
    
    logger.info("")
    logger.info("OUTPUTS GENERATED:")
    logger.info(f"📁 Results directory: {experiment_logger.experiment_dir}")
    logger.info(f"📊 HTML report: {experiment_logger.experiment_name}_report.html")
    logger.info(f"📈 Visualizations: visualizations/ folder")
    logger.info(f"📋 Logs: {experiment_logger.logs_dir}")
    
    logger.info("="*80)
    logger.info("🎉 READY FOR SCREENSHOT AND REPORT SUBMISSION!")
    logger.info("="*80)


def run_experiment(models_to_run: Optional[List[str]] = None,
                  experiment_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Run the complete text classification experiment.
    
    Args:
        models_to_run: Optional list of models to run (default: all)
        experiment_name: Optional custom experiment name
        
    Returns:
        Dictionary with all experiment results
    """
    
    # Setup experiment logging
    experiment_logger = setup_experiment_logging(experiment_name)
    logger = logging.getLogger(__name__)
    
    try:
        # Override models if specified
        if models_to_run:
            config.MODELS_TO_EVALUATE = models_to_run
            logger.info(f"Running custom model subset: {models_to_run}")
        
        # Load and prepare data
        X_train, X_test, y_train, y_test, label_encoder, stats = load_and_prepare_data(experiment_logger)
        
        # Combine data for cross-validation
        import numpy as np
        X_all = np.concatenate([X_train, X_test])
        y_all = np.concatenate([y_train, y_test])
        
        # Initialize models
        models = initialize_models()
        logger.info(f"Initialized {len(models)} models: {list(models.keys())}")
        
        # Run hold-out evaluation
        holdout_results, evaluator = run_holdout_evaluation(
            models, X_train, X_test, y_train, y_test, label_encoder, experiment_logger
        )
        
        # Run cross-validation
        cv_results = run_cross_validation(models, X_all, y_all, experiment_logger)
        
        # Generate results and reports
        comparison_df, detailed_report, best_model, best_score = generate_results_and_reports(
            holdout_results, cv_results, evaluator, experiment_logger
        )
        
        # Print final summary
        print_final_summary(comparison_df, best_model, best_score, experiment_logger)
        
        # Finalize experiment
        experiment_dir = experiment_logger.finalize_experiment('completed')
        
        return {
            'experiment_name': experiment_logger.experiment_name,
            'experiment_dir': str(experiment_dir),
            'holdout_results': holdout_results,
            'cv_results': cv_results,
            'comparison_df': comparison_df,
            'best_model': best_model,
            'best_score': best_score,
            'detailed_report': detailed_report
        }
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        experiment_logger.finalize_experiment('failed')
        raise


def main():
    """Main entry point for the experiment."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="PTIT Text Classification Experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main                           # Run all models
  python -m src.main --models SVM LSTM         # Run specific models
  python -m src.main --name my_experiment      # Custom experiment name
        """
    )
    
    parser.add_argument(
        '--models', 
        nargs='+', 
        choices=['SVM', 'LSTM', 'BERT', 'PhoBERT'],
        help='Models to run (default: all)'
    )
    
    parser.add_argument(
        '--name',
        type=str,
        help='Custom experiment name'
    )
    
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick run with SVM and LSTM only'
    )
    
    args = parser.parse_args()
    
    # Determine models to run
    if args.quick:
        models_to_run = ['SVM', 'LSTM']
    elif args.models:
        models_to_run = args.models
    else:
        models_to_run = None  # Run all
    
    # Run experiment
    try:
        results = run_experiment(
            models_to_run=models_to_run,
            experiment_name=args.name
        )
        
        print(f"\n🎉 Experiment completed successfully!")
        print(f"📁 Results saved in: {results['experiment_dir']}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⚠️  Experiment interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Experiment failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
