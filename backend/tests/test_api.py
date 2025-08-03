from fastapi.testclient import TestClient
import sys
import os

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from main import app
from clustering import ClusteringEngine


# Fixtures
def client():
    # Manually initialize clustering engine for tests
    import main
    if main.clustering_engine is None:
        main.clustering_engine = ClusteringEngine()
    return TestClient(app)


def sample_data():
    return [
        [1.0, 2.0],
        [1.1, 2.1],
        [0.9, 1.9],
        [5.0, 6.0],
        [5.1, 6.1],
        [4.9, 5.9],
        [9.0, 10.0],
        [9.1, 10.1],
        [8.9, 9.9]
    ]


def small_sample_data():
    return [
        [1.0, 2.0],
        [1.1, 2.1],
        [0.9, 1.9],
        [5.0, 6.0],
        [5.1, 6.1],
        [4.9, 5.9]
    ]


# Health endpoint tests
def test_root_endpoint():
    """Test root endpoint"""
    client_instance = client()
    response = client_instance.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "message" in data


def test_health_endpoint():
    """Test health check endpoint"""
    client_instance = client()
    response = client_instance.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "message" in data


# Clustering endpoint tests
def test_cluster_kmeans_success():
    """Test successful K-Means clustering"""
    client_instance = client()
    test_data = sample_data()
    
    request_data = {
        "data": test_data,
        "algorithm": "kmeans",
        "optimize_params": False,
        "n_clusters_range": [3]
    }
    
    response = client_instance.post("/cluster", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert "labels" in data
    assert "n_clusters" in data
    assert "algorithm" in data
    assert "best_params" in data
    assert "scores" in data
    assert data["algorithm"] == "kmeans"
    assert len(data["labels"]) == len(test_data)


def test_cluster_hdbscan_success():
    """Test successful HDBSCAN clustering"""
    client_instance = client()
    test_data = sample_data()
    
    request_data = {
        "data": test_data,
        "algorithm": "hdbscan",
        "optimize_params": False,
        "min_cluster_size_range": [3],
        "min_samples_range": [2]
    }
    
    response = client_instance.post("/cluster", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert "labels" in data
    assert "n_clusters" in data
    assert "algorithm" in data
    assert "best_params" in data
    assert "scores" in data
    assert data["algorithm"] == "hdbscan"
    assert len(data["labels"]) == len(test_data)


def test_cluster_with_optimization():
    """Test clustering with parameter optimization"""
    client_instance = client()
    test_data = sample_data()
    
    request_data = {
        "data": test_data,
        "algorithm": "kmeans",
        "optimize_params": True,
        "n_clusters_range": [2, 3, 4]
    }
    
    response = client_instance.post("/cluster", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert "optimization_results" in data
    assert "best_score" in data["optimization_results"]
    assert "all_results" in data["optimization_results"]
    assert "n_tested_combinations" in data["optimization_results"]


def test_cluster_empty_data():
    """Test clustering with empty data"""
    client_instance = client()
    
    request_data = {
        "data": [],
        "algorithm": "kmeans"
    }
    
    response = client_instance.post("/cluster", json=request_data)
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_cluster_insufficient_data():
    """Test clustering with insufficient data points"""
    client_instance = client()
    
    request_data = {
        "data": [[1.0, 2.0]],
        "algorithm": "kmeans"
    }
    
    response = client_instance.post("/cluster", json=request_data)
    assert response.status_code == 400
    assert "at least 2" in response.json()["detail"].lower()


def test_cluster_inconsistent_dimensions():
    """Test clustering with inconsistent data dimensions"""
    client_instance = client()
    
    request_data = {
        "data": [
            [1.0, 2.0],
            [1.1, 2.1, 3.0]  # Different dimension
        ],
        "algorithm": "kmeans"
    }
    
    response = client_instance.post("/cluster", json=request_data)
    assert response.status_code == 400
    assert "dimensionality" in response.json()["detail"].lower()


def test_cluster_invalid_algorithm():
    """Test clustering with invalid algorithm"""
    client_instance = client()
    test_data = sample_data()
    
    request_data = {
        "data": test_data,
        "algorithm": "invalid_algorithm"
    }
    
    response = client_instance.post("/cluster", json=request_data)
    assert response.status_code == 422  # Validation error


# Convenience endpoint tests
def test_kmeans_convenience_endpoint():
    """Test K-Means convenience endpoint"""
    client_instance = client()
    test_data = small_sample_data()
    
    request_data = {
        "data": test_data,
        "n_clusters_range": [2],
        "optimize_params": False
    }
    
    response = client_instance.post("/cluster/kmeans", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["algorithm"] == "kmeans"
    assert len(data["labels"]) == len(test_data)


def test_hdbscan_convenience_endpoint():
    """Test HDBSCAN convenience endpoint"""
    client_instance = client()
    test_data = small_sample_data()
    
    request_data = {
        "data": test_data,
        "min_cluster_size_range": [2],
        "min_samples_range": [1],
        "optimize_params": False
    }
    
    response = client_instance.post("/cluster/hdbscan", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    assert data["algorithm"] == "hdbscan"
    assert len(data["labels"]) == len(test_data)


# Score validation tests
def test_scores_structure():
    """Test that scores have correct structure and types"""
    client_instance = client()
    test_data = [
        [1.0, 2.0],
        [1.1, 2.1],
        [5.0, 6.0],
        [5.1, 6.1]
    ]
    
    request_data = {
        "data": test_data,
        "algorithm": "kmeans",
        "optimize_params": False,
        "n_clusters_range": [2]
    }
    
    response = client_instance.post("/cluster", json=request_data)
    assert response.status_code == 200
    
    data = response.json()
    scores = data["scores"]
    
    # Check that required score keys exist
    expected_scores = ["silhouette_score", "calinski_harabasz_score", "davies_bouldin_score"]
    for score_name in expected_scores:
        assert score_name in scores
        # Score can be float or None
        assert isinstance(scores[score_name], (float, int, type(None)))


def test_scores_with_single_cluster():
    """Test scores handling when only one cluster is possible"""
    client_instance = client()
    
    # Use identical points to force single cluster scenario
    identical_data = [[1.0, 1.0]] * 3
    
    request_data = {
        "data": identical_data,
        "algorithm": "kmeans",
        "optimize_params": False,
        "n_clusters_range": [1]
    }
    
    response = client_instance.post("/cluster", json=request_data)
    # This should either succeed with appropriate scores or fail gracefully
    assert response.status_code in [200, 400]