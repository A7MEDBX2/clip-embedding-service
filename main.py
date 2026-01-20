"""
FastAPI Microservice for CLIP Image Embeddings
Generates 512-dimensional embeddings using clip-ViT-B-32 model
Optimized for Railway deployment
"""

import os
import io
import logging
import time
from typing import List, Optional
from contextlib import asynccontextmanager

import torch
import requests
from PIL import Image
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl, Field, validator
from sentence_transformers import SentenceTransformer
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model instance
model = None
MODEL_NAME = 'clip-ViT-B-32'
EMBEDDING_DIMENSION = 512
DOWNLOAD_TIMEOUT = 15  # seconds
MAX_BATCH_SIZE = 10

# Pydantic Models
class ImageEmbedRequest(BaseModel):
    """Request model for single image embedding"""
    image_url: HttpUrl = Field(..., description="URL of the image to process")
    
    @validator('image_url')
    def validate_url(cls, v):
        url_str = str(v)
        if not url_str.startswith(('http://', 'https://')):
            raise ValueError('Image URL must start with http:// or https://')
        return v

class BatchEmbedRequest(BaseModel):
    """Request model for batch image embedding"""
    image_urls: List[HttpUrl] = Field(..., description="List of image URLs to process")
    
    @validator('image_urls')
    def validate_batch_size(cls, v):
        if len(v) == 0:
            raise ValueError('image_urls list cannot be empty')
        if len(v) > MAX_BATCH_SIZE:
            raise ValueError(f'Maximum batch size is {MAX_BATCH_SIZE} images')
        return v

class EmbeddingResponse(BaseModel):
    """Response model for single embedding"""
    embedding: List[float] = Field(..., description=f"{EMBEDDING_DIMENSION}-dimensional embedding vector")
    dimension: int = Field(..., description="Dimension of the embedding")
    model: str = Field(..., description="Model used for embedding generation")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")

class BatchEmbeddingResponse(BaseModel):
    """Response model for batch embeddings"""
    embeddings: List[List[float]] = Field(..., description="List of embedding vectors")
    dimension: int = Field(..., description="Dimension of each embedding")
    model: str = Field(..., description="Model used for embedding generation")
    count: int = Field(..., description="Number of embeddings generated")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")

class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether the CLIP model is loaded")
    model_name: str = Field(..., description="Name of the loaded model")
    embedding_dimension: int = Field(..., description="Dimension of embeddings")
    device: str = Field(..., description="Device used for inference (cpu/cuda)")
    timestamp: float = Field(..., description="Current timestamp")

class ErrorResponse(BaseModel):
    """Response model for errors"""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Additional error details")
    status_code: int = Field(..., description="HTTP status code")


def load_model():
    """Load CLIP model at startup"""
    global model
    try:
        logger.info(f"Loading CLIP model: {MODEL_NAME}")
        model = SentenceTransformer(MODEL_NAME)
        
        # Set device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        
        logger.info(f"Model loaded successfully on device: {device}")
        logger.info(f"Embedding dimension: {EMBEDDING_DIMENSION}")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return False


def download_image(image_url: str) -> Image.Image:
    """
    Download and preprocess image from URL
    
    Args:
        image_url: URL of the image to download
        
    Returns:
        PIL Image object in RGB format
        
    Raises:
        HTTPException: If download fails or image is invalid
    """
    try:
        logger.info(f"Downloading image from: {image_url}")
        
        # Download with timeout
        response = requests.get(
            image_url,
            timeout=DOWNLOAD_TIMEOUT,
            headers={'User-Agent': 'CLIP-Embedding-Service/1.0'}
        )
        response.raise_for_status()
        
        # Validate content type
        content_type = response.headers.get('content-type', '')
        if not content_type.startswith('image/'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid content type: {content_type}. Expected image/*"
            )
        
        # Open and convert image
        image = Image.open(io.BytesIO(response.content))
        
        # Convert RGBA to RGB if necessary
        if image.mode == 'RGBA':
            logger.info("Converting RGBA image to RGB")
            rgb_image = Image.new('RGB', image.size, (255, 255, 255))
            rgb_image.paste(image, mask=image.split()[3])  # Use alpha channel as mask
            image = rgb_image
        elif image.mode != 'RGB':
            logger.info(f"Converting {image.mode} image to RGB")
            image = image.convert('RGB')
        
        logger.info(f"Image loaded successfully: {image.size}, mode: {image.mode}")
        return image
        
    except requests.Timeout:
        raise HTTPException(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            detail=f"Image download timed out after {DOWNLOAD_TIMEOUT} seconds"
        )
    except requests.RequestException as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to download image: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process image: {str(e)}"
        )


def generate_embedding(image: Image.Image) -> List[float]:
    """
    Generate embedding for a single image
    
    Args:
        image: PIL Image object
        
    Returns:
        List of floats representing the embedding vector
    """
    global model
    
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    try:
        # Generate embedding
        with torch.no_grad():
            embedding = model.encode(image, convert_to_tensor=True)
            embedding = embedding.cpu().numpy().tolist()
        
        return embedding
        
    except Exception as e:
        logger.error(f"Error generating embedding: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate embedding: {str(e)}"
        )


# Lifespan context manager for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events"""
    # Startup
    logger.info("Starting CLIP Embedding Service")
    success = load_model()
    if not success:
        logger.error("Failed to load model during startup")
    
    yield
    
    # Shutdown
    logger.info("Shutting down CLIP Embedding Service")


# Initialize FastAPI app
app = FastAPI(
    title="CLIP Image Embedding Service",
    description="Microservice for generating image embeddings using CLIP model",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            status_code=exc.status_code
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle unexpected exceptions"""
    logger.error(f"Unexpected error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
        ).dict()
    )


# Routes
@app.get("/", response_model=dict)
async def root():
    """Root endpoint - basic health check"""
    return {
        "service": "CLIP Image Embedding Service",
        "status": "online",
        "version": "1.0.0",
        "model": MODEL_NAME
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check endpoint"""
    global model
    
    device = "unknown"
    if model is not None:
        device = str(model.device)
    
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_name=MODEL_NAME,
        embedding_dimension=EMBEDDING_DIMENSION,
        device=device,
        timestamp=time.time()
    )


@app.post("/embed", response_model=EmbeddingResponse)
async def embed_image(request: ImageEmbedRequest):
    """
    Generate embedding for a single image
    
    Args:
        request: ImageEmbedRequest with image_url
        
    Returns:
        EmbeddingResponse with 512-dimensional embedding vector
    """
    start_time = time.time()
    
    try:
        # Download and preprocess image
        image = download_image(str(request.image_url))
        
        # Generate embedding
        embedding = generate_embedding(image)
        
        # Calculate processing time
        processing_time_ms = (time.time() - start_time) * 1000
        
        logger.info(f"Embedding generated in {processing_time_ms:.2f}ms")
        
        return EmbeddingResponse(
            embedding=embedding,
            dimension=len(embedding),
            model=MODEL_NAME,
            processing_time_ms=processing_time_ms
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in embed_image: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/embed/batch", response_model=BatchEmbeddingResponse)
async def embed_images_batch(request: BatchEmbedRequest):
    """
    Generate embeddings for multiple images
    
    Args:
        request: BatchEmbedRequest with list of image_urls (max 10)
        
    Returns:
        BatchEmbeddingResponse with list of embedding vectors
    """
    start_time = time.time()
    
    try:
        embeddings = []
        failed_urls = []
        
        for idx, image_url in enumerate(request.image_urls):
            try:
                logger.info(f"Processing image {idx + 1}/{len(request.image_urls)}")
                
                # Download and preprocess image
                image = download_image(str(image_url))
                
                # Generate embedding
                embedding = generate_embedding(image)
                embeddings.append(embedding)
                
            except Exception as e:
                logger.error(f"Failed to process image {image_url}: {str(e)}")
                failed_urls.append(str(image_url))
                # Continue processing other images
        
        if len(embeddings) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to process any images in the batch"
            )
        
        # Calculate processing time
        processing_time_ms = (time.time() - start_time) * 1000
        
        logger.info(
            f"Batch embedding completed: {len(embeddings)}/{len(request.image_urls)} "
            f"successful in {processing_time_ms:.2f}ms"
        )
        
        if failed_urls:
            logger.warning(f"Failed URLs: {failed_urls}")
        
        return BatchEmbeddingResponse(
            embeddings=embeddings,
            dimension=len(embeddings[0]) if embeddings else 0,
            model=MODEL_NAME,
            count=len(embeddings),
            processing_time_ms=processing_time_ms
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in embed_images_batch: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


if __name__ == "__main__":
    # Get port from environment variable (Railway sets this)
    port = int(os.environ.get("PORT", 8000))
    
    logger.info(f"Starting server on port {port}")
    
    # Run with uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",  # Required for Railway
        port=port,
        log_level="info"
    )
