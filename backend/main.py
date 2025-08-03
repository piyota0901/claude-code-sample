import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from clustering import ClusteringEngine
from models import (
    ClusteringAlgorithm,
    ClusteringRequest,
    ClusteringResult,
    HealthResponse,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global clustering engine instance
clustering_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifespan
    """
    global clustering_engine
    # Startup
    logger.info("Starting ML Clustering API...")
    clustering_engine = ClusteringEngine()
    logger.info("Clustering engine initialized")
    yield
    # Shutdown
    logger.info("Shutting down ML Clustering API...")


# Create FastAPI app
app = FastAPI(
    title="ML Clustering API",
    description="FastAPI-based machine learning clustering API with K-Means++ and HDBSCAN support",
    version="0.1.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=HealthResponse)
async def root():
    """
    Health check endpoint
    """
    return HealthResponse()


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Detailed health check endpoint
    """
    return HealthResponse(
        status="healthy",
        message="ML Clustering API is running and ready to process requests"
    )


@app.post("/cluster", response_model=ClusteringResult)
async def cluster_data(request: ClusteringRequest):
    """
    Perform clustering on the provided data
    
    This endpoint supports both K-Means++ and HDBSCAN algorithms with optional 
    parameter optimization using grid search.
    
    - **K-Means++**: Specify n_clusters_range and optional kmeans_params
    - **HDBSCAN**: Specify min_cluster_size_range, min_samples_range and optional hdbscan_params
    - **Parameter Optimization**: Set optimize_params=True for grid search optimization
    """
    global clustering_engine
    
    if clustering_engine is None:
        raise HTTPException(status_code=500, detail="Clustering engine not initialized")
    
    # Validate input data
    if not request.data:
        raise HTTPException(status_code=400, detail="Data cannot be empty")
    
    if len(request.data) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 data points for clustering")
    
    # Check data consistency
    if not all(len(row) == len(request.data[0]) for row in request.data):
        raise HTTPException(status_code=400, detail="All data points must have the same dimensionality")
    
    try:
        # Prepare parameters based on algorithm
        params = {}
        
        if request.algorithm == "kmeans":
            if request.n_clusters_range:
                params["n_clusters_range"] = request.n_clusters_range
            if request.kmeans_params:
                params["kmeans_params"] = request.kmeans_params
                
        elif request.algorithm == "hdbscan":
            if request.min_cluster_size_range:
                params["min_cluster_size_range"] = request.min_cluster_size_range
            if request.min_samples_range:
                params["min_samples_range"] = request.min_samples_range
            if request.hdbscan_params:
                params["hdbscan_params"] = request.hdbscan_params
        
        # Perform clustering
        result = await clustering_engine.perform_clustering(
            data=request.data,
            algorithm=request.algorithm,
            optimize_params=request.optimize_params,
            **params
        )
        
        return ClusteringResult(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Clustering failed: {e}")
        raise HTTPException(status_code=500, detail=f"Internal error during clustering: {str(e)}")


@app.post("/cluster/kmeans", response_model=ClusteringResult)
async def cluster_kmeans(
    data: list[list[float]],
    n_clusters_range: list[int] = None,
    optimize_params: bool = True,
    additional_params: dict = None
):
    """
    Convenience endpoint for K-Means++ clustering
    """
    request = ClusteringRequest(
        data=data,
        algorithm=ClusteringAlgorithm.KMEANS,
        optimize_params=optimize_params,
        n_clusters_range=n_clusters_range,
        kmeans_params=additional_params
    )
    return await cluster_data(request)


@app.post("/cluster/hdbscan", response_model=ClusteringResult)
async def cluster_hdbscan(
    data: list[list[float]],
    min_cluster_size_range: list[int] = None,
    min_samples_range: list[int] = None,
    optimize_params: bool = True,
    additional_params: dict = None
):
    """
    Convenience endpoint for HDBSCAN clustering
    """
    request = ClusteringRequest(
        data=data,
        algorithm=ClusteringAlgorithm.HDBSCAN,
        optimize_params=optimize_params,
        min_cluster_size_range=min_cluster_size_range,
        min_samples_range=min_samples_range,
        hdbscan_params=additional_params
    )
    return await cluster_data(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)