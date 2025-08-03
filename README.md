# ML Clustering API with React Frontend

A full-stack machine learning clustering application with FastAPI backend and React frontend.

## Project Structure

```
claude-code-sample/
├── backend/               # FastAPI backend
│   ├── src/              # Source code
│   ├── tests/            # Unit tests
│   ├── pyproject.toml    # Python dependencies
│   └── CLAUDE.md         # Backend documentation
└── frontend/             # React frontend
    └── clustering-ui/    # Vite + React app
        ├── src/          # Source code
        └── package.json  # Node dependencies
```

## Features

### Backend (FastAPI)
- **K-Means++** and **HDBSCAN** clustering algorithms
- Parameter optimization with grid search
- Comprehensive evaluation metrics (silhouette, Calinski-Harabasz, Davies-Bouldin scores)
- Async processing with ThreadPoolExecutor
- CORS-enabled API with detailed error handling
- Health check endpoints
- Comprehensive test suite with pytest

### Frontend (React + TypeScript)
- Interactive clustering configuration form
- Real-time visualization with charts
- Detailed results display with metrics
- Parameter optimization results
- Responsive design
- Error handling and loading states

## Quick Start

### Backend Setup

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Install dependencies:
   ```bash
   pip install -e .
   # or with dev dependencies:
   pip install -e ".[dev]"
   ```

3. Start the API server:
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

4. Run tests:
   ```bash
   pytest
   ```

### Frontend Setup

1. Navigate to the frontend directory:
   ```bash
   cd frontend/clustering-ui
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Start the development server:
   ```bash
   npm run dev
   ```

4. Open your browser to `http://localhost:5173`

## API Endpoints

- `GET /` - Root health check
- `GET /health` - Detailed health check
- `POST /cluster` - Main clustering endpoint (supports both algorithms)
- `POST /cluster/kmeans` - K-Means++ specific endpoint
- `POST /cluster/hdbscan` - HDBSCAN specific endpoint

## Usage

1. Start both backend and frontend servers
2. Open the frontend in your browser
3. Configure clustering parameters:
   - Choose algorithm (K-Means++ or HDBSCAN)
   - Enter data points in JSON format
   - Set algorithm-specific parameters
   - Enable/disable parameter optimization
4. Click "Run Clustering" to process
5. View results including:
   - Cluster visualization
   - Evaluation metrics
   - Optimization details
   - Parameter recommendations

## Example Data

Sample 2D data points (already pre-filled in the form):
```json
[
  [1.0, 2.0], [1.1, 2.1], [0.9, 1.9],
  [5.0, 6.0], [5.1, 6.1], [4.9, 5.9],
  [9.0, 10.0], [9.1, 10.1], [8.9, 9.9]
]
```

## Development

### Backend Commands
```bash
# Format code
ruff format .

# Lint code
ruff check .

# Type checking
mypy .

# Run tests
pytest
```

### Frontend Commands
```bash
# Development server
npm run dev

# Build for production
npm run build

# Preview production build
npm run preview

# Lint
npm run lint
```

## Architecture

### Backend
- **FastAPI**: Web framework with automatic API documentation
- **scikit-learn**: K-Means++ implementation
- **HDBSCAN**: Advanced density-based clustering
- **Pydantic**: Data validation and serialization
- **asyncio**: Async processing for better performance

### Frontend
- **React 18**: Modern React with hooks
- **TypeScript**: Type safety and better development experience
- **Vite**: Fast build tool and development server
- **Recharts**: Interactive data visualization
- **CSS Grid/Flexbox**: Responsive layout

## License

This project is for demonstration purposes.