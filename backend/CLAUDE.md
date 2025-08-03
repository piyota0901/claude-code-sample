# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a FastAPI-based machine learning clustering API that provides K-Means++ and HDBSCAN clustering algorithms with parameter optimization capabilities. The project uses async processing and includes comprehensive evaluation metrics.

## Architecture

### Core Components

- **main.py**: FastAPI application with clustering endpoints
- **models.py**: Pydantic models for request/response validation
- **clustering.py**: Core clustering engine with async processing
- **example_usage.py**: API testing and usage examples

### Key Features

- Async clustering with ThreadPoolExecutor
- Grid search parameter optimization for both algorithms
- Comprehensive evaluation metrics (silhouette, Calinski-Harabasz, Davies-Bouldin scores)
- CORS-enabled API with detailed error handling
- Health check endpoints

## Common Commands

```bash
# Install dependencies
pip install -e .
pip install -e ".[dev]"  # with dev dependencies

# Start the API server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
# or use the script defined in pyproject.toml:
start-api

# Run tests and examples
python example_usage.py

# Code quality
ruff format .  # format code
ruff check .   # lint code
mypy .         # type checking

# Testing
pytest  # run tests (if test files exist)
```

## API Endpoints

- `POST /cluster` - Main clustering endpoint (supports both algorithms)
- `POST /cluster/kmeans` - K-Means++ specific endpoint
- `POST /cluster/hdbscan` - HDBSCAN specific endpoint
- `GET /health` - Health check

## Development Notes

- The clustering engine uses async processing with ThreadPoolExecutor for CPU-intensive tasks
- Parameter optimization uses scikit-learn's ParameterGrid for systematic grid search
- HDBSCAN handles noise points with label -1
- All clustering results include detailed evaluation scores and optimization results