import pytest
import numpy as np
import sys
import os

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from clustering import ClusteringEngine
from models import ClusteringAlgorithm


# Fixtures
def engine():
    return ClusteringEngine()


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
        [5.0, 6.0],
        [5.1, 6.1],
        [9.0, 10.0],
        [9.1, 10.1]
    ]


# Core clustering tests
@pytest.mark.asyncio
async def test_kmeans_clustering():
    """Test K-Means clustering without optimization"""
    engine_instance = engine()
    test_data = sample_data()
    
    result = await engine_instance.perform_clustering(
        data=test_data,
        algorithm=ClusteringAlgorithm.KMEANS,
        optimize_params=False,
        n_clusters_range=[3]
    )
    
    assert "labels" in result
    assert "n_clusters" in result
    assert "algorithm" in result
    assert "best_params" in result
    assert "scores" in result
    
    assert result["algorithm"] == ClusteringAlgorithm.KMEANS
    assert result["n_clusters"] == 3
    assert len(result["labels"]) == len(test_data)
    assert all(isinstance(label, int) for label in result["labels"])


@pytest.mark.asyncio
async def test_hdbscan_clustering():
    """Test HDBSCAN clustering without optimization"""
    engine_instance = engine()
    test_data = sample_data()
    
    result = await engine_instance.perform_clustering(
        data=test_data,
        algorithm=ClusteringAlgorithm.HDBSCAN,
        optimize_params=False,
        min_cluster_size_range=[3],
        min_samples_range=[2]
    )
    
    assert "labels" in result
    assert "n_clusters" in result
    assert "algorithm" in result
    assert "best_params" in result
    assert "scores" in result
    
    assert result["algorithm"] == ClusteringAlgorithm.HDBSCAN
    assert len(result["labels"]) == len(test_data)
    assert all(isinstance(label, int) for label in result["labels"])


@pytest.mark.asyncio
async def test_kmeans_with_optimization():
    """Test K-Means clustering with parameter optimization"""
    engine_instance = engine()
    test_data = sample_data()
    
    result = await engine_instance.perform_clustering(
        data=test_data,
        algorithm=ClusteringAlgorithm.KMEANS,
        optimize_params=True,
        n_clusters_range=[2, 3, 4]
    )
    
    assert "optimization_results" in result
    assert "best_score" in result["optimization_results"]
    assert "all_results" in result["optimization_results"]
    assert "n_tested_combinations" in result["optimization_results"]
    
    # Check that multiple combinations were tested
    assert result["optimization_results"]["n_tested_combinations"] >= 3
    assert len(result["optimization_results"]["all_results"]) >= 3


@pytest.mark.asyncio
async def test_hdbscan_with_optimization():
    """Test HDBSCAN clustering with parameter optimization"""
    engine_instance = engine()
    test_data = sample_data()
    
    result = await engine_instance.perform_clustering(
        data=test_data,
        algorithm=ClusteringAlgorithm.HDBSCAN,
        optimize_params=True,
        min_cluster_size_range=[2, 3],
        min_samples_range=[1, 2]
    )
    
    assert "optimization_results" in result
    # HDBSCAN might not find valid clusters for all parameter combinations
    # so we check that optimization was attempted
    assert "n_tested_combinations" in result["optimization_results"]


@pytest.mark.asyncio
async def test_invalid_algorithm():
    """Test error handling for invalid algorithm"""
    engine_instance = engine()
    test_data = sample_data()
    
    with pytest.raises(ValueError, match="Unsupported algorithm"):
        await engine_instance.perform_clustering(
            data=test_data,
            algorithm="invalid_algorithm",
            optimize_params=False
        )


# Score calculation tests
def test_calculate_scores():
    """Test score calculation functionality"""
    engine_instance = engine()
    test_data = sample_data()
    X = np.array(test_data)
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    
    scores = engine_instance._calculate_scores(X, labels)
    
    # Check that all expected scores are present
    expected_scores = ["silhouette_score", "calinski_harabasz_score", "davies_bouldin_score"]
    for score_name in expected_scores:
        assert score_name in scores
        # Score should be a number or None
        assert isinstance(scores[score_name], (float, int, type(None)))
    
    # Silhouette score should be between -1 and 1 (if not None)
    if scores["silhouette_score"] is not None:
        assert -1 <= scores["silhouette_score"] <= 1


def test_calculate_scores_with_noise():
    """Test score calculation with noise points (HDBSCAN scenario)"""
    engine_instance = engine()
    test_data = sample_data()
    X = np.array(test_data)
    labels = np.array([0, 0, 0, 1, 1, 1, -1, -1, -1])  # -1 indicates noise
    
    scores = engine_instance._calculate_scores(X, labels)
    
    # Should handle noise points correctly
    assert "silhouette_score" in scores
    assert "calinski_harabasz_score" in scores
    assert "davies_bouldin_score" in scores


def test_calculate_scores_single_cluster():
    """Test score calculation when only one cluster exists"""
    engine_instance = engine()
    test_data = sample_data()
    X = np.array(test_data)
    labels = np.array([0] * len(test_data))
    
    scores = engine_instance._calculate_scores(X, labels)
    
    # Should handle single cluster scenario gracefully
    assert scores["silhouette_score"] == -1.0
    assert scores["calinski_harabasz_score"] == 0.0
    assert scores["davies_bouldin_score"] is None  # Should be None due to inf conversion


def test_calculate_scores_insufficient_points():
    """Test score calculation with insufficient non-noise points"""
    engine_instance = engine()
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    labels = np.array([-1, 0])  # Only one non-noise point
    
    scores = engine_instance._calculate_scores(X, labels)
    
    # Should handle insufficient points gracefully
    assert scores["silhouette_score"] == -1.0
    assert scores["calinski_harabasz_score"] == 0.0
    assert scores["davies_bouldin_score"] is None


# Parameter optimization tests
def test_optimize_kmeans_params():
    """Test K-Means parameter optimization"""
    engine_instance = engine()
    test_data = small_sample_data()
    X = np.array(test_data)
    
    result = engine_instance._optimize_kmeans_params(
        X=X,
        n_clusters_range=[2, 3],
        additional_params={}
    )
    
    assert "best_params" in result
    assert "optimization_results" in result
    assert result["best_params"]["n_clusters"] in [2, 3]
    assert "n_init" in result["best_params"]
    assert "random_state" in result["best_params"]


def test_optimize_hdbscan_params():
    """Test HDBSCAN parameter optimization"""
    engine_instance = engine()
    test_data = small_sample_data()
    X = np.array(test_data)
    
    result = engine_instance._optimize_hdbscan_params(
        X=X,
        min_cluster_size_range=[2, 3],
        min_samples_range=[1, 2],
        additional_params={}
    )
    
    # HDBSCAN optimization might fall back to defaults if no valid clusters found
    assert "best_params" in result
    assert "optimization_results" in result
    
    if "note" not in result["optimization_results"]:
        # If optimization succeeded
        assert result["best_params"]["min_cluster_size"] in [2, 3]
        assert result["best_params"]["min_samples"] in [1, 2]


def test_fit_kmeans():
    """Test individual K-Means fitting"""
    engine_instance = engine()
    test_data = small_sample_data()
    X = np.array(test_data)
    params = {"n_clusters": 2, "random_state": 42, "init": "k-means++"}
    
    result = engine_instance._fit_kmeans(X, params)
    
    assert "labels" in result
    assert "n_clusters" in result
    assert "scores" in result
    assert result["n_clusters"] == 2
    assert len(result["labels"]) == len(test_data)


def test_fit_hdbscan():
    """Test individual HDBSCAN fitting"""
    engine_instance = engine()
    test_data = small_sample_data()
    X = np.array(test_data)
    params = {"min_cluster_size": 2, "min_samples": 1}
    
    result = engine_instance._fit_hdbscan(X, params)
    
    assert "labels" in result
    assert "n_clusters" in result
    assert "scores" in result
    assert len(result["labels"]) == len(test_data)
    # n_clusters can be 0 if HDBSCAN finds only noise