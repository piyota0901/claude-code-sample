import { useState } from 'react';
import './App.css';
import ClusteringForm from './components/ClusteringForm';
import ClusteringResults from './components/ClusteringResults';
import type { ClusteringRequest, ClusteringResult } from './types/clustering';

function App() {
  const [result, setResult] = useState<ClusteringResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleClusteringRequest = async (request: ClusteringRequest) => {
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('http://localhost:8000/cluster', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(request),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || `HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An unknown error occurred');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>ML Clustering API Demo</h1>
        <p>Clustering with K-Means++ and HDBSCAN algorithms</p>
      </header>

      <main className="App-main">
        <div className="container">
          <div className="form-section">
            <ClusteringForm onSubmit={handleClusteringRequest} loading={loading} />
            
            {error && (
              <div className="error-message">
                <h3>Error:</h3>
                <p>{error}</p>
              </div>
            )}
          </div>

          <div className="results-section">
            {loading && (
              <div className="loading">
                <p>Processing clustering...</p>
                <div className="spinner"></div>
              </div>
            )}

            {result && <ClusteringResults result={result} />}
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
