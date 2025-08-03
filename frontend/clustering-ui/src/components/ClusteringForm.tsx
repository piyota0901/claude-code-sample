import React, { useState } from 'react';
import type { ClusteringRequest, ClusteringAlgorithm } from '../types/clustering';

interface ClusteringFormProps {
  onSubmit: (request: ClusteringRequest) => void;
  loading: boolean;
}

const ClusteringForm: React.FC<ClusteringFormProps> = ({ onSubmit, loading }) => {
  const [algorithm, setAlgorithm] = useState<ClusteringAlgorithm>('kmeans');
  const [optimizeParams, setOptimizeParams] = useState(true);
  const [dataInput, setDataInput] = useState('[[1.0, 2.0], [1.1, 2.1], [0.9, 1.9], [5.0, 6.0], [5.1, 6.1], [4.9, 5.9], [9.0, 10.0], [9.1, 10.1], [8.9, 9.9]]');
  
  // K-Means parameters
  const [nClustersRange, setNClustersRange] = useState('2,3,4');
  
  // HDBSCAN parameters
  const [minClusterSizeRange, setMinClusterSizeRange] = useState('2,3,4');
  const [minSamplesRange, setMinSamplesRange] = useState('1,2,3');

  const parseData = (input: string): number[][] => {
    try {
      const parsed = JSON.parse(input);
      if (!Array.isArray(parsed)) throw new Error('Data must be an array');
      return parsed;
    } catch (error) {
      throw new Error('Invalid JSON format');
    }
  };

  const parseRangeString = (input: string): number[] => {
    return input.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    
    try {
      const data = parseData(dataInput);
      
      const request: ClusteringRequest = {
        data,
        algorithm,
        optimize_params: optimizeParams,
      };

      if (algorithm === 'kmeans') {
        request.n_clusters_range = parseRangeString(nClustersRange);
      } else if (algorithm === 'hdbscan') {
        request.min_cluster_size_range = parseRangeString(minClusterSizeRange);
        request.min_samples_range = parseRangeString(minSamplesRange);
      }

      onSubmit(request);
    } catch (error) {
      alert(`Error: ${error instanceof Error ? error.message : 'Unknown error'}`);
    }
  };

  const loadSampleData = () => {
    setDataInput('[[1.0, 2.0], [1.1, 2.1], [0.9, 1.9], [5.0, 6.0], [5.1, 6.1], [4.9, 5.9], [9.0, 10.0], [9.1, 10.1], [8.9, 9.9]]');
  };

  return (
    <div className="clustering-form">
      <h2>Clustering Configuration</h2>
      
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label htmlFor="algorithm">Algorithm:</label>
          <select
            id="algorithm"
            value={algorithm}
            onChange={(e) => setAlgorithm(e.target.value as ClusteringAlgorithm)}
            disabled={loading}
          >
            <option value="kmeans">K-Means++</option>
            <option value="hdbscan">HDBSCAN</option>
          </select>
        </div>

        <div className="form-group">
          <label>
            <input
              type="checkbox"
              checked={optimizeParams}
              onChange={(e) => setOptimizeParams(e.target.checked)}
              disabled={loading}
            />
            Optimize Parameters
          </label>
        </div>

        <div className="form-group">
          <label htmlFor="data">Data Points (JSON format):</label>
          <textarea
            id="data"
            value={dataInput}
            onChange={(e) => setDataInput(e.target.value)}
            rows={6}
            cols={60}
            disabled={loading}
            placeholder="Enter data points as JSON array, e.g., [[1.0, 2.0], [3.0, 4.0]]"
          />
          <button type="button" onClick={loadSampleData} disabled={loading}>
            Load Sample Data
          </button>
        </div>

        {algorithm === 'kmeans' && (
          <div className="algorithm-params">
            <h3>K-Means++ Parameters</h3>
            <div className="form-group">
              <label htmlFor="n-clusters">Number of Clusters Range (comma-separated):</label>
              <input
                id="n-clusters"
                type="text"
                value={nClustersRange}
                onChange={(e) => setNClustersRange(e.target.value)}
                disabled={loading}
                placeholder="e.g., 2,3,4"
              />
            </div>
          </div>
        )}

        {algorithm === 'hdbscan' && (
          <div className="algorithm-params">
            <h3>HDBSCAN Parameters</h3>
            <div className="form-group">
              <label htmlFor="min-cluster-size">Min Cluster Size Range (comma-separated):</label>
              <input
                id="min-cluster-size"
                type="text"
                value={minClusterSizeRange}
                onChange={(e) => setMinClusterSizeRange(e.target.value)}
                disabled={loading}
                placeholder="e.g., 2,3,4"
              />
            </div>
            <div className="form-group">
              <label htmlFor="min-samples">Min Samples Range (comma-separated):</label>
              <input
                id="min-samples"
                type="text"
                value={minSamplesRange}
                onChange={(e) => setMinSamplesRange(e.target.value)}
                disabled={loading}
                placeholder="e.g., 1,2,3"
              />
            </div>
          </div>
        )}

        <div className="form-actions">
          <button type="submit" disabled={loading}>
            {loading ? 'Processing...' : 'Run Clustering'}
          </button>
        </div>
      </form>
    </div>
  );
};

export default ClusteringForm;