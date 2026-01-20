# CLIP Image Embedding Microservice

FastAPI-based microservice for generating 512-dimensional image embeddings using the CLIP (clip-ViT-B-32) model. Designed for seamless deployment on Railway and integration with Node.js backends.

## 🚀 Features

- **CLIP Model**: Uses `clip-ViT-B-32` model for generating high-quality 512-dimensional embeddings
- **Batch Processing**: Process up to 10 images in a single request
- **Production Ready**: Includes health checks, comprehensive logging, and error handling
- **CORS Enabled**: Ready for cross-origin requests from any frontend
- **Docker Optimized**: Lightweight container with health checks
- **Railway Compatible**: Configured for one-click Railway deployment

## 📋 API Endpoints

### 1. Root Endpoint
```http
GET /
```
Returns service information and status.

**Response:**
```json
{
  "service": "CLIP Image Embedding Service",
  "version": "1.0.0",
  "status": "running",
  "model": "clip-ViT-B-32",
  "embedding_dimension": 512
}
```

### 2. Health Check
```http
GET /health
```
Detailed health status including model availability.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "clip-ViT-B-32",
  "embedding_dimension": 512,
  "timestamp": "2026-01-20T10:30:45.123456"
}
```

### 3. Single Image Embedding
```http
POST /embed
Content-Type: application/json
```

**Request Body:**
```json
{
  "image_url": "https://example.com/image.jpg"
}
```

**Response (Success):**
```json
{
  "embedding": [0.123, -0.456, 0.789, ...],
  "dimension": 512,
  "processing_time": 1.234
}
```

**Response (Error):**
```json
{
  "detail": "Failed to download image: Connection timeout"
}
```

### 4. Batch Image Embeddings
```http
POST /embed/batch
Content-Type: application/json
```

**Request Body:**
```json
{
  "image_urls": [
    "https://example.com/image1.jpg",
    "https://example.com/image2.jpg"
  ]
}
```

**Response:**
```json
{
  "embeddings": [
    {
      "image_url": "https://example.com/image1.jpg",
      "embedding": [0.123, -0.456, ...],
      "dimension": 512,
      "success": true
    },
    {
      "image_url": "https://example.com/image2.jpg",
      "embedding": null,
      "dimension": 512,
      "success": false,
      "error": "Invalid image format"
    }
  ],
  "total": 2,
  "successful": 1,
  "failed": 1,
  "processing_time": 2.456
}
```

## 🛠️ Local Development

### Prerequisites
- Python 3.11+
- pip

### Installation

1. **Clone and navigate:**
```bash
cd ai_service
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Run the service:**
```bash
python main.py
```

The service will start on `http://localhost:8000`

### Testing Locally

**Health check:**
```bash
curl http://localhost:8000/health
```

**Single embedding:**
```bash
curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4"}'
```

**Batch embeddings:**
```bash
curl -X POST http://localhost:8000/embed/batch \
  -H "Content-Type: application/json" \
  -d '{
    "image_urls": [
      "https://images.unsplash.com/photo-1506905925346-21bda4d32df4",
      "https://images.unsplash.com/photo-1469474968028-56623f02e42e"
    ]
  }'
```

## 🐳 Docker

### Build Image
```bash
docker build -t clip-embedding-service .
```

### Run Container
```bash
docker run -p 8000:8000 clip-embedding-service
```

### Run with Custom Port
```bash
docker run -p 9000:9000 -e PORT=9000 clip-embedding-service
```

### Health Check
```bash
docker ps  # Check HEALTH status
```

## 🚂 Railway Deployment

### Method 1: GitHub Integration (Recommended)

1. **Initialize Git repository:**
```bash
cd ai_service
git init
git add .
git commit -m "Initial commit: CLIP embedding service"
```

2. **Push to GitHub:**
```bash
git remote add origin https://github.com/yourusername/clip-embedding-service.git
git branch -M main
git push -u origin main
```

3. **Deploy on Railway:**
   - Go to [railway.app](https://railway.app)
   - Click "New Project" → "Deploy from GitHub repo"
   - Select your repository
   - Railway auto-detects Dockerfile and deploys
   - Get your service URL: `https://your-service.railway.app`

4. **Configure (Optional):**
   - Add custom domain
   - Set environment variables if needed
   - Configure auto-deploy on push

### Method 2: Railway CLI

1. **Install Railway CLI:**
```bash
# macOS/Linux
curl -fsSL https://railway.app/install.sh | sh

# Windows (PowerShell)
iwr https://railway.app/install.ps1 | iex
```

2. **Login:**
```bash
railway login
```

3. **Initialize and deploy:**
```bash
cd ai_service
railway init
railway up
```

4. **Get service URL:**
```bash
railway domain
```

### Method 3: Docker Hub

1. **Build and tag:**
```bash
docker build -t yourusername/clip-embedding-service:latest .
docker push yourusername/clip-embedding-service:latest
```

2. **Deploy on Railway:**
   - Create new project
   - Select "Deploy Docker Image"
   - Enter: `yourusername/clip-embedding-service:latest`
   - Configure port: 8000

## ⚙️ Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8000` | Port the service listens on |
| `PYTHONUNBUFFERED` | `1` | Ensures logs are streamed in real-time |

## 💰 Cost Estimates (Railway)

**Hobby Plan (Free tier):**
- $5/month credit
- Good for testing and low traffic
- May sleep after inactivity

**Usage-Based Pricing:**
- ~$0.000463/GB-hour RAM
- ~$0.000231/vCPU-hour
- Estimated: **$10-20/month** for continuous operation with 1GB RAM

**Recommended Resources:**
- **RAM**: 1-2 GB (model loading requires ~800MB)
- **CPU**: 0.5-1 vCPU
- **Scaling**: Start with 1 instance, scale based on usage

## 🔧 Technical Details

### Model Information
- **Model**: `clip-ViT-B-32` (OpenAI CLIP)
- **Output Dimension**: 512
- **Input**: Images via URL
- **Preprocessing**: Automatic RGBA → RGB conversion
- **Format Support**: JPEG, PNG, WebP, BMP

### Performance
- **Model Load Time**: ~10-15 seconds (startup)
- **Single Embedding**: ~500-1000ms
- **Batch (10 images)**: ~2-4 seconds
- **Download Timeout**: 15 seconds per image

### Error Handling
- Invalid URLs → 422 Unprocessable Entity
- Download failures → 400 Bad Request
- Image processing errors → 400 Bad Request
- Model not loaded → 503 Service Unavailable
- Server errors → 500 Internal Server Error

## 🔗 Node.js Integration

See `config/ai.config.js` for the complete Node.js integration layer.

**Basic usage:**
```javascript
const AIService = require('./config/ai.config');

const ai = new AIService('https://your-service.railway.app');

// Generate embedding
const result = await ai.generateEmbedding('https://example.com/image.jpg');
console.log(result.embedding); // [0.123, -0.456, ...]

// Health check
const health = await ai.healthCheck();
console.log(health.model_loaded); // true

// Batch processing
const results = await ai.generateBatchEmbeddings([
  'https://example.com/image1.jpg',
  'https://example.com/image2.jpg'
]);
```

## 📊 Monitoring

### Health Check Endpoint
Use `/health` for uptime monitoring and alerting:
```bash
# Every 60 seconds
*/1 * * * * curl -f https://your-service.railway.app/health || alert
```

### Logs
View logs in Railway dashboard or via CLI:
```bash
railway logs
```

### Key Metrics to Monitor
- Response time (target: <2s for single image)
- Error rate (target: <5%)
- Memory usage (should stay under 1.5GB)
- Model load status

## 🐛 Troubleshooting

**Model not loading:**
- Check available memory (needs ~800MB)
- Increase Railway memory allocation
- Check logs: `railway logs`

**Slow responses:**
- Check image download time
- Verify image URLs are accessible
- Consider using CDN for source images
- Check Railway region vs. image source location

**Out of memory:**
- Reduce batch size
- Increase RAM allocation on Railway
- Check for memory leaks in logs

**CORS issues:**
- Service has CORS enabled for all origins
- Check client-side request headers
- Verify URL is correct

## 📝 License

MIT License - Free to use for commercial and personal projects

## 🤝 Support

For issues or questions:
1. Check Railway logs: `railway logs`
2. Test locally with same image URLs
3. Verify health endpoint: `/health`
4. Check Railway service status

## 🔄 Updates

**Version 1.0.0** (January 2026)
- Initial release
- CLIP ViT-B-32 model
- Batch processing support
- Railway deployment ready
