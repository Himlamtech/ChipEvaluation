# PTIT Text Classification Project Makefile
# ========================================

.PHONY: help install test run clean lint format

# Default target
help:
	@echo "PTIT Text Classification Project"
	@echo "================================"
	@echo ""
	@echo "Available commands:"
	@echo "  install     - Install dependencies using UV"
	@echo "  test        - Run all tests"
	@echo "  test-cov    - Run tests with coverage"
	@echo "  run         - Run complete experiment"
	@echo "  run-quick   - Run quick experiment (SVM + LSTM)"
	@echo "  run-svm     - Run SVM model only"
	@echo "  lint        - Run code linting"
	@echo "  format      - Format code with black"
	@echo "  clean       - Clean generated files"
	@echo "  setup       - Complete project setup"
	@echo ""

# Project setup
setup: install
	@echo "✅ Project setup completed!"
	@echo "Run 'make run-quick' to test the setup"

# Install dependencies
install:
	@echo "📦 Installing dependencies with UV..."
	uv venv
	uv pip install -e .
	@echo "✅ Dependencies installed!"

# Testing
test:
	@echo "🧪 Running tests..."
	python -m pytest tests/ -v

test-cov:
	@echo "🧪 Running tests with coverage..."
	python -m pytest tests/ --cov=src --cov-report=html --cov-report=term

# Running experiments
run:
	@echo "🚀 Running complete experiment (all 4 models)..."
	python -m src.main

run-quick:
	@echo "⚡ Running quick experiment (SVM + LSTM)..."
	python -m src.main --quick

run-svm:
	@echo "🔧 Running SVM model only..."
	python -m src.main --models SVM

run-bert:
	@echo "🤖 Running BERT models..."
	python -m src.main --models BERT PhoBERT

# Code quality
lint:
	@echo "🔍 Running linting..."
	python -m flake8 src/ tests/
	python -m mypy src/

format:
	@echo "🎨 Formatting code..."
	python -m black src/ tests/
	python -m isort src/ tests/

# Cleanup
clean:
	@echo "🧹 Cleaning generated files..."
	rm -rf results/
	rm -rf logs/
	rm -rf models/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf __pycache__/
	find . -type d -name "__pycache__" -delete
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	@echo "✅ Cleanup completed!"

# Project info
info:
	@echo "Project: PTIT Text Classification"
	@echo "Structure:"
	@tree -I 'venv|__pycache__|*.pyc|.git' -L 3
