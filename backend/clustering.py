import asyncio
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import hdbscan
from concurrent.futures import ThreadPoolExecutor
import logging
from models import ClusteringAlgorithm

logger = logging.getLogger(__name__)


class ClusteringEngine:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    async def perform_clustering(
        self,
        data: List[List[float]],
        algorithm: ClusteringAlgorithm,
        optimize_params: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Perform clustering with optional parameter optimization
        """
        X = np.array(data)
        
        if algorithm == ClusteringAlgorithm.KMEANS:
            return await self._cluster_kmeans(X, optimize_params, **kwargs)
        elif algorithm == ClusteringAlgorithm.HDBSCAN:
            return await self._cluster_hdbscan(X, optimize_params, **kwargs)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    async def _cluster_kmeans(
        self,
        X: np.ndarray,
        optimize_params: bool,
        n_clusters_range: Optional[List[int]] = None,
        kmeans_params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Perform K-Means++ clustering with optional parameter optimization
        """
        loop = asyncio.get_event_loop()
        
        if optimize_params:
            return await loop.run_in_executor(
                self.executor,
                self._optimize_kmeans_params,
                X,
                n_clusters_range,
                kmeans_params or {}
            )
        else:
            # Use default parameters
            n_clusters = n_clusters_range[0] if n_clusters_range else 3
            params = {"n_clusters": n_clusters, "init": "k-means++", "random_state": 42}
            params.update(kmeans_params or {})
            
            return await loop.run_in_executor(
                self.executor,
                self._fit_kmeans,
                X,
                params
            )
    
    def _optimize_kmeans_params(
        self,
        X: np.ndarray,
        n_clusters_range: Optional[List[int]],
        additional_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Optimize K-Means parameters using grid search
        """
        if n_clusters_range is None:
            n_clusters_range = list(range(2, min(len(X), 11)))
        
        base_params = {
            "init": ["k-means++"],
            "random_state": [42],
            "n_init": [10]
        }
        base_params.update(additional_params)
        
        best_score = -1
        best_params = None
        best_labels = None
        all_results = []
        
        for n_clusters in n_clusters_range:
            param_grid = {"n_clusters": [n_clusters], **base_params}
            
            for params in ParameterGrid(param_grid):
                try:
                    result = self._fit_kmeans(X, params)
                    score = result["scores"]["silhouette_score"]
                    
                    all_results.append({
                        "params": params.copy(),
                        "score": score,
                        "scores": result["scores"]
                    })
                    
                    if score > best_score:
                        best_score = score
                        best_params = params.copy()
                        best_labels = result["labels"]
                        
                except Exception as e:
                    logger.warning(f"Failed to fit K-Means with params {params}: {e}")
                    continue
        
        if best_params is None:
            raise ValueError("Failed to find valid K-Means parameters")
        
        # Calculate final scores with best parameters
        scores = self._calculate_scores(X, best_labels)
        
        return {
            "labels": best_labels,
            "n_clusters": len(set(best_labels)),
            "algorithm": ClusteringAlgorithm.KMEANS,
            "best_params": best_params,
            "scores": scores,
            "optimization_results": {
                "best_score": best_score,
                "all_results": all_results,
                "n_tested_combinations": len(all_results)
            }
        }
    
    def _fit_kmeans(self, X: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fit K-Means model with given parameters
        """
        kmeans = KMeans(**params)
        labels = kmeans.fit_predict(X)
        scores = self._calculate_scores(X, labels)
        
        return {
            "labels": labels.tolist(),
            "n_clusters": len(set(labels)),
            "algorithm": ClusteringAlgorithm.KMEANS,
            "best_params": params,
            "scores": scores
        }
    
    async def _cluster_hdbscan(
        self,
        X: np.ndarray,
        optimize_params: bool,
        min_cluster_size_range: Optional[List[int]] = None,
        min_samples_range: Optional[List[int]] = None,
        hdbscan_params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Perform HDBSCAN clustering with optional parameter optimization
        """
        loop = asyncio.get_event_loop()
        
        if optimize_params:
            return await loop.run_in_executor(
                self.executor,
                self._optimize_hdbscan_params,
                X,
                min_cluster_size_range,
                min_samples_range,
                hdbscan_params or {}
            )
        else:
            # Use default parameters
            min_cluster_size = min_cluster_size_range[0] if min_cluster_size_range else 5
            min_samples = min_samples_range[0] if min_samples_range else 3
            params = {
                "min_cluster_size": min_cluster_size,
                "min_samples": min_samples
            }
            params.update(hdbscan_params or {})
            
            return await loop.run_in_executor(
                self.executor,
                self._fit_hdbscan,
                X,
                params
            )
    
    def _optimize_hdbscan_params(
        self,
        X: np.ndarray,
        min_cluster_size_range: Optional[List[int]],
        min_samples_range: Optional[List[int]],
        additional_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Optimize HDBSCAN parameters using grid search
        """
        if min_cluster_size_range is None:
            min_cluster_size_range = [5, 10, 15, 20]
        if min_samples_range is None:
            min_samples_range = [1, 3, 5]
        
        base_params = additional_params.copy()
        
        best_score = -1
        best_params = None
        best_labels = None
        all_results = []
        
        param_grid = {
            "min_cluster_size": min_cluster_size_range,
            "min_samples": min_samples_range,
            **{k: [v] for k, v in base_params.items()}
        }
        
        for params in ParameterGrid(param_grid):
            try:
                result = self._fit_hdbscan(X, params)
                
                # Skip if no clusters found (all noise)
                if result["n_clusters"] == 0:
                    continue
                
                score = result["scores"]["silhouette_score"]
                
                all_results.append({
                    "params": params.copy(),
                    "score": score,
                    "scores": result["scores"]
                })
                
                if score > best_score:
                    best_score = score
                    best_params = params.copy()
                    best_labels = result["labels"]
                    
            except Exception as e:
                logger.warning(f"Failed to fit HDBSCAN with params {params}: {e}")
                continue
        
        if best_params is None:
            # Fallback to default parameters if optimization fails
            default_params = {"min_cluster_size": 5, "min_samples": 3}
            result = self._fit_hdbscan(X, default_params)
            result["optimization_results"] = {
                "best_score": result["scores"]["silhouette_score"],
                "all_results": [],
                "n_tested_combinations": 0,
                "note": "Optimization failed, using default parameters"
            }
            return result
        
        # Calculate final scores with best parameters
        scores = self._calculate_scores(X, best_labels)
        
        return {
            "labels": best_labels,
            "n_clusters": len(set(label for label in best_labels if label != -1)),
            "algorithm": ClusteringAlgorithm.HDBSCAN,
            "best_params": best_params,
            "scores": scores,
            "optimization_results": {
                "best_score": best_score,
                "all_results": all_results,
                "n_tested_combinations": len(all_results)
            }
        }
    
    def _fit_hdbscan(self, X: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fit HDBSCAN model with given parameters
        """
        clusterer = hdbscan.HDBSCAN(**params)
        labels = clusterer.fit_predict(X)
        scores = self._calculate_scores(X, labels)
        
        n_clusters = len(set(label for label in labels if label != -1))
        
        return {
            "labels": labels.tolist(),
            "n_clusters": n_clusters,
            "algorithm": ClusteringAlgorithm.HDBSCAN,
            "best_params": params,
            "scores": scores
        }
    
    def _calculate_scores(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float | None]:
        """
        Calculate clustering evaluation scores and sanitize for JSON
        """
        import math
        scores = {}

        # Filter out noise points for HDBSCAN (labeled as -1)
        mask = labels != -1
        if np.sum(mask) < 2:
            scores = {"silhouette_score": -1.0, "calinski_harabasz_score": 0.0, "davies_bouldin_score": float('inf')}
        else:
            X_filtered = X[mask]
            labels_filtered = labels[mask]
            n_clusters = len(set(labels_filtered))
            if n_clusters < 2:
                scores = {"silhouette_score": -1.0, "calinski_harabasz_score": 0.0, "davies_bouldin_score": float('inf')}
            else:
                try:
                    scores["silhouette_score"] = float(silhouette_score(X_filtered, labels_filtered))
                except:
                    scores["silhouette_score"] = -1.0
                try:
                    scores["calinski_harabasz_score"] = float(calinski_harabasz_score(X_filtered, labels_filtered))
                except:
                    scores["calinski_harabasz_score"] = 0.0
                try:
                    scores["davies_bouldin_score"] = float(davies_bouldin_score(X_filtered, labels_filtered))
                except:
                    scores["davies_bouldin_score"] = float('inf')

        # Sanitize scores for JSON
        for k, v in scores.items():
            if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
                scores[k] = None
        return scores