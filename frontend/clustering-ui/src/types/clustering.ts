export type ClusteringAlgorithm = 'kmeans' | 'hdbscan';

export interface ClusteringRequest {
  data: number[][];
  algorithm: ClusteringAlgorithm;
  optimize_params?: boolean;
  
  // K-Means++ specific parameters
  n_clusters_range?: number[];
  kmeans_params?: Record<string, any>;
  
  // HDBSCAN specific parameters
  min_cluster_size_range?: number[];
  min_samples_range?: number[];
  hdbscan_params?: Record<string, any>;
}

export interface ClusteringScores {
  silhouette_score: number | null;
  calinski_harabasz_score: number | null;
  davies_bouldin_score: number | null;
}

export interface OptimizationResults {
  best_score: number;
  all_results: Array<{
    params: Record<string, any>;
    score: number;
    scores: ClusteringScores;
  }>;
  n_tested_combinations: number;
  note?: string;
}

export interface ClusteringResult {
  labels: number[];
  n_clusters: number;
  algorithm: ClusteringAlgorithm;
  best_params: Record<string, any>;
  scores: ClusteringScores;
  optimization_results?: OptimizationResults;
}

export interface DataPoint {
  x: number;
  y: number;
  cluster: number;
}