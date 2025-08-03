from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, ConfigDict
from enum import Enum


class ClusteringAlgorithm(str, Enum):
    KMEANS = "kmeans"
    HDBSCAN = "hdbscan"


class ClusteringRequest(BaseModel):
    data: List[List[float]] = Field(..., description="2D array of data points to cluster")
    algorithm: ClusteringAlgorithm = Field(..., description="Clustering algorithm to use")
    optimize_params: bool = Field(default=True, description="Whether to perform parameter optimization")
    
    # K-Means++ specific parameters
    n_clusters_range: Optional[List[int]] = Field(
        default=None, 
        description="Range of clusters to try for K-Means (e.g., [2, 3, 4, 5])"
    )
    kmeans_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional K-Means parameters for grid search"
    )
    
    # HDBSCAN specific parameters  
    min_cluster_size_range: Optional[List[int]] = Field(
        default=None,
        description="Range of min_cluster_size values for HDBSCAN"
    )
    min_samples_range: Optional[List[int]] = Field(
        default=None,
        description="Range of min_samples values for HDBSCAN"
    )
    hdbscan_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional HDBSCAN parameters for grid search"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "data": [[1.0, 2.0], [2.0, 3.0], [10.0, 11.0], [11.0, 12.0]],
                "algorithm": "kmeans",
                "optimize_params": True,
                "n_clusters_range": [2, 3, 4]
            }
        }
    )


class ClusteringResult(BaseModel):
    labels: List[int] = Field(..., description="Cluster labels for each data point")
    n_clusters: int = Field(..., ge=0, description="Number of clusters found")
    algorithm: ClusteringAlgorithm = Field(..., description="Algorithm used")
    best_params: Dict[str, Any] = Field(..., description="Best parameters found during optimization")
    scores: Dict[str, Optional[float]] = Field(..., description="Clustering evaluation scores")
    optimization_results: Optional[Dict[str, Any]] = Field(
        default=None, 
        description="Detailed results from parameter optimization"
    )
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "labels": [0, 0, 1, 1],
                "n_clusters": 2,
                "algorithm": "kmeans",
                "best_params": {"n_clusters": 2, "random_state": 42},
                "scores": {"silhouette_score": 0.85, "calinski_harabasz_score": 15.2},
                "optimization_results": {
                    "best_score": 0.85,
                    "all_scores": [0.65, 0.85, 0.72]
                }
            }
        }
    )


class HealthResponse(BaseModel):
    status: str = "healthy"
    message: str = "ML Clustering API is running"