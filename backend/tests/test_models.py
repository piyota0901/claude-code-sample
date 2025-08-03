import pytest
from pydantic import ValidationError
import sys
import os

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import (
    ClusteringAlgorithm,
    ClusteringRequest,
    ClusteringResult,
    HealthResponse
)


# ClusteringAlgorithm enum tests
def test_valid_algorithms():
    """Test valid algorithm values"""
    assert ClusteringAlgorithm.KMEANS == "kmeans"
    assert ClusteringAlgorithm.HDBSCAN == "hdbscan"


def test_algorithm_comparison():
    """Test algorithm enum comparison"""
    assert ClusteringAlgorithm.KMEANS != ClusteringAlgorithm.HDBSCAN
    assert ClusteringAlgorithm.KMEANS == "kmeans"
    assert ClusteringAlgorithm.HDBSCAN == "hdbscan"


# ClusteringRequest model tests
def test_valid_kmeans_request():
    """Test valid K-Means request"""
    request_data = {
        "data": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        "algorithm": "kmeans",
        "optimize_params": True,
        "n_clusters_range": [2, 3, 4]
    }
    
    request = ClusteringRequest(**request_data)
    assert request.algorithm == ClusteringAlgorithm.KMEANS
    assert request.optimize_params is True
    assert request.n_clusters_range == [2, 3, 4]
    assert request.data == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]


def test_valid_hdbscan_request():
    """Test valid HDBSCAN request"""
    request_data = {
        "data": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        "algorithm": "hdbscan",
        "optimize_params": False,
        "min_cluster_size_range": [2, 3],
        "min_samples_range": [1, 2]
    }
    
    request = ClusteringRequest(**request_data)
    assert request.algorithm == ClusteringAlgorithm.HDBSCAN
    assert request.optimize_params is False
    assert request.min_cluster_size_range == [2, 3]
    assert request.min_samples_range == [1, 2]


def test_default_values():
    """Test default values in request"""
    minimal_request = {
        "data": [[1.0, 2.0], [3.0, 4.0]],
        "algorithm": "kmeans"
    }
    
    request = ClusteringRequest(**minimal_request)
    assert request.optimize_params is True  # Default value
    assert request.n_clusters_range is None
    assert request.kmeans_params is None
    assert request.min_cluster_size_range is None
    assert request.min_samples_range is None
    assert request.hdbscan_params is None


def test_additional_params():
    """Test additional parameters"""
    request_data = {
        "data": [[1.0, 2.0], [3.0, 4.0]],
        "algorithm": "kmeans",
        "kmeans_params": {"n_init": 20, "max_iter": 500}
    }
    
    request = ClusteringRequest(**request_data)
    assert request.kmeans_params == {"n_init": 20, "max_iter": 500}


def test_invalid_algorithm():
    """Test invalid algorithm value"""
    with pytest.raises(ValidationError):
        ClusteringRequest(
            data=[[1.0, 2.0]],
            algorithm="invalid_algorithm"
        )


def test_empty_data():
    """Test empty data validation"""
    # This should be valid at model level - business logic validation happens in API
    request = ClusteringRequest(
        data=[],
        algorithm="kmeans"
    )
    assert request.data == []


def test_invalid_data_format():
    """Test invalid data format"""
    with pytest.raises(ValidationError):
        ClusteringRequest(
            data="invalid_data_format",
            algorithm="kmeans"
        )


def test_non_numeric_data():
    """Test non-numeric data values"""
    with pytest.raises(ValidationError):
        ClusteringRequest(
            data=[["a", "b"], ["c", "d"]],
            algorithm="kmeans"
        )


# ClusteringResult model tests
def test_valid_result():
    """Test valid clustering result"""
    result_data = {
        "labels": [0, 0, 1, 1],
        "n_clusters": 2,
        "algorithm": "kmeans",
        "best_params": {"n_clusters": 2, "random_state": 42},
        "scores": {
            "silhouette_score": 0.85,
            "calinski_harabasz_score": 15.2,
            "davies_bouldin_score": 0.8
        }
    }
    
    result = ClusteringResult(**result_data)
    assert result.labels == [0, 0, 1, 1]
    assert result.n_clusters == 2
    assert result.algorithm == ClusteringAlgorithm.KMEANS
    assert result.best_params == {"n_clusters": 2, "random_state": 42}
    assert result.scores["silhouette_score"] == 0.85


def test_result_with_optimization_results():
    """Test result with optimization information"""
    result_data = {
        "labels": [0, 1, 0, 1],
        "n_clusters": 2,
        "algorithm": "hdbscan",
        "best_params": {"min_cluster_size": 2},
        "scores": {"silhouette_score": 0.7},
        "optimization_results": {
            "best_score": 0.7,
            "all_results": [0.5, 0.7, 0.6],
            "n_tested_combinations": 3
        }
    }
    
    result = ClusteringResult(**result_data)
    assert result.optimization_results is not None
    assert result.optimization_results["best_score"] == 0.7
    assert len(result.optimization_results["all_results"]) == 3


def test_scores_with_none_values():
    """Test scores with None values (for inf/nan cases)"""
    result_data = {
        "labels": [0, 0, 0],
        "n_clusters": 1,
        "algorithm": "kmeans",
        "best_params": {"n_clusters": 1},
        "scores": {
            "silhouette_score": -1.0,
            "calinski_harabasz_score": 0.0,
            "davies_bouldin_score": None  # This was inf, converted to None
        }
    }
    
    result = ClusteringResult(**result_data)
    assert result.scores["davies_bouldin_score"] is None
    assert result.scores["silhouette_score"] == -1.0


def test_negative_clusters():
    """Test invalid negative cluster count"""
    with pytest.raises(ValidationError):
        ClusteringResult(
            labels=[0, 1],
            n_clusters=-1,  # Invalid
            algorithm="kmeans",
            best_params={},
            scores={}
        )


def test_mismatched_labels_clusters():
    """Test result where labels don't match n_clusters"""
    # This should be valid at model level - business logic validation is elsewhere
    result = ClusteringResult(
        labels=[0, 1, 2],  # 3 different labels
        n_clusters=2,       # But claims 2 clusters
        algorithm="kmeans",
        best_params={},
        scores={}
    )
    assert result.n_clusters == 2  # Model doesn't validate this relationship


def test_missing_required_fields():
    """Test missing required fields"""
    with pytest.raises(ValidationError):
        ClusteringResult(
            labels=[0, 1],
            # Missing n_clusters, algorithm, best_params, scores
        )


def test_invalid_algorithm_in_result():
    """Test invalid algorithm in result"""
    with pytest.raises(ValidationError):
        ClusteringResult(
            labels=[0, 1],
            n_clusters=2,
            algorithm="invalid_algorithm",
            best_params={},
            scores={}
        )


# HealthResponse model tests
def test_default_health_response():
    """Test default health response"""
    response = HealthResponse()
    assert response.status == "healthy"
    assert response.message == "ML Clustering API is running"


def test_custom_health_response():
    """Test custom health response"""
    response = HealthResponse(
        status="degraded",
        message="API is running but with reduced performance"
    )
    assert response.status == "degraded"
    assert response.message == "API is running but with reduced performance"


def test_health_response_serialization():
    """Test health response can be serialized to dict"""
    response = HealthResponse()
    data = response.model_dump()
    assert data["status"] == "healthy"
    assert data["message"] == "ML Clustering API is running"


# Edge cases and validation tests
def test_large_dataset_request():
    """Test request with large dataset"""
    large_data = [[float(i), float(i+1)] for i in range(1000)]
    request = ClusteringRequest(
        data=large_data,
        algorithm="kmeans"
    )
    assert len(request.data) == 1000


def test_high_dimensional_data():
    """Test request with high-dimensional data"""
    high_dim_data = [[float(i) for i in range(100)] for _ in range(10)]
    request = ClusteringRequest(
        data=high_dim_data,
        algorithm="hdbscan"
    )
    assert len(request.data[0]) == 100


def test_single_point_data():
    """Test request with single data point"""
    request = ClusteringRequest(
        data=[[1.0, 2.0]],
        algorithm="kmeans"
    )
    assert len(request.data) == 1


def test_extreme_score_values():
    """Test result with extreme score values"""
    result = ClusteringResult(
        labels=[0, 1],
        n_clusters=2,
        algorithm="kmeans",
        best_params={},
        scores={
            "silhouette_score": -1.0,    # Minimum possible
            "calinski_harabasz_score": 1e6,  # Very large
            "davies_bouldin_score": None      # Was inf
        }
    )
    assert result.scores["silhouette_score"] == -1.0
    assert result.scores["calinski_harabasz_score"] == 1e6
    assert result.scores["davies_bouldin_score"] is None