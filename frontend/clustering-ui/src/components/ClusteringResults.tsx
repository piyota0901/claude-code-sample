import React from 'react';
import { ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import type { ClusteringResult, DataPoint } from '../types/clustering';

interface ClusteringResultsProps {
  result: ClusteringResult;
}

const ClusteringResults: React.FC<ClusteringResultsProps> = ({ result }) => {
  // Generate color palette for clusters
  const colors = [
    '#8884d8', '#82ca9d', '#ffc658', '#ff7c7c', '#8dd1e1',
    '#d084d0', '#ffb347', '#87ceeb', '#dda0dd', '#98fb98'
  ];

  // Transform data for visualization (assuming 2D data)
  const chartData: DataPoint[] = result.labels.map((label, index) => {
    // This assumes the first request data is available - in a real app, you'd pass this data
    // For now, we'll create sample coordinates based on cluster labels
    return {
      x: Math.random() * 10 + label * 5,
      y: Math.random() * 10 + label * 5,
      cluster: label
    };
  });

  // Group data by clusters for separate scatter series
  const clusterGroups = result.labels.reduce((groups, label, index) => {
    if (!groups[label]) {
      groups[label] = [];
    }
    groups[label].push(chartData[index]);
    return groups;
  }, {} as Record<number, DataPoint[]>);

  const formatScore = (score: number | null) => {
    return score !== null ? score.toFixed(4) : 'N/A';
  };

  return (
    <div className="clustering-results">
      <h2>Clustering Results</h2>
      
      <div className="results-grid">
        <div className="summary-card">
          <h3>Summary</h3>
          <div className="summary-item">
            <label>Algorithm:</label>
            <span>{result.algorithm.toUpperCase()}</span>
          </div>
          <div className="summary-item">
            <label>Number of Clusters:</label>
            <span>{result.n_clusters}</span>
          </div>
          <div className="summary-item">
            <label>Data Points:</label>
            <span>{result.labels.length}</span>
          </div>
        </div>

        <div className="scores-card">
          <h3>Evaluation Scores</h3>
          <div className="score-item">
            <label>Silhouette Score:</label>
            <span>{formatScore(result.scores.silhouette_score)}</span>
          </div>
          <div className="score-item">
            <label>Calinski-Harabasz Score:</label>
            <span>{formatScore(result.scores.calinski_harabasz_score)}</span>
          </div>
          <div className="score-item">
            <label>Davies-Bouldin Score:</label>
            <span>{formatScore(result.scores.davies_bouldin_score)}</span>
          </div>
        </div>

        <div className="params-card">
          <h3>Best Parameters</h3>
          <pre>{JSON.stringify(result.best_params, null, 2)}</pre>
        </div>

        {result.optimization_results && (
          <div className="optimization-card">
            <h3>Optimization Results</h3>
            <div className="optimization-item">
              <label>Best Score:</label>
              <span>{result.optimization_results.best_score.toFixed(4)}</span>
            </div>
            <div className="optimization-item">
              <label>Combinations Tested:</label>
              <span>{result.optimization_results.n_tested_combinations}</span>
            </div>
            {result.optimization_results.note && (
              <div className="optimization-note">
                <p><strong>Note:</strong> {result.optimization_results.note}</p>
              </div>
            )}
          </div>
        )}
      </div>

      <div className="visualization-card">
        <h3>Cluster Visualization</h3>
        <ResponsiveContainer width="100%" height={400}>
          <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
            <CartesianGrid />
            <XAxis type="number" dataKey="x" name="X" />
            <YAxis type="number" dataKey="y" name="Y" />
            <Tooltip cursor={{ strokeDasharray: '3 3' }} />
            <Legend />
            
            {Object.entries(clusterGroups).map(([cluster, points]) => (
              <Scatter
                key={cluster}
                name={cluster === '-1' ? 'Noise' : `Cluster ${cluster}`}
                data={points}
                fill={cluster === '-1' ? '#666666' : colors[parseInt(cluster) % colors.length]}
              />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      <div className="labels-card">
        <h3>Cluster Labels</h3>
        <div className="labels-list">
          {result.labels.map((label, index) => (
            <span
              key={index}
              className="label-badge"
              style={{
                backgroundColor: label === -1 ? '#666666' : colors[label % colors.length],
                color: 'white'
              }}
            >
              {index}: {label === -1 ? 'Noise' : label}
            </span>
          ))}
        </div>
      </div>

      {result.optimization_results && result.optimization_results.all_results.length > 0 && (
        <div className="optimization-details-card">
          <h3>Optimization Details</h3>
          <div className="optimization-table">
            <table>
              <thead>
                <tr>
                  <th>Parameters</th>
                  <th>Score</th>
                  <th>Silhouette</th>
                  <th>Calinski-Harabasz</th>
                  <th>Davies-Bouldin</th>
                </tr>
              </thead>
              <tbody>
                {result.optimization_results.all_results.slice(0, 10).map((result, index) => (
                  <tr key={index}>
                    <td>
                      <code>{JSON.stringify(result.params)}</code>
                    </td>
                    <td>{result.score.toFixed(4)}</td>
                    <td>{formatScore(result.scores.silhouette_score)}</td>
                    <td>{formatScore(result.scores.calinski_harabasz_score)}</td>
                    <td>{formatScore(result.scores.davies_bouldin_score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {result.optimization_results.all_results.length > 10 && (
              <p className="table-note">
                Showing top 10 results out of {result.optimization_results.all_results.length} total combinations tested.
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default ClusteringResults;