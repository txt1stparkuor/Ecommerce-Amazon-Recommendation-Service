"""
Recommendation Microservice – FastAPI
Chạy: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import logging
import joblib
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
from fastapi import FastAPI, Query, HTTPException, Depends, Security, status, Response
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from recommender import HybridRecommender

# Load environment variables from .env file
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ───────────────────── Security & Config ─────────────────────
INTERNAL_SECRET_TOKEN = os.getenv("INTERNAL_SECRET_TOKEN", "default-internal-secret-key")
API_KEY_NAME = "X-Internal-Token"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def verify_internal_token(token: Optional[str] = Security(api_key_header)):
    """
    Validates that incoming requests contain the valid internal secret token.
    Allows Spring Boot backend to authenticate securely while blocking unauthorized external callers.
    """
    if not token or token != INTERNAL_SECRET_TOKEN:
        logger.warning("Unauthorized access attempt: invalid or missing %s", API_KEY_NAME)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Missing or invalid internal security token."
        )
    return token


MODEL_PATH = os.getenv("MODEL_PATH", "models/recommender_model.pkl")
CSV_PATH = os.getenv("CSV_PATH", "data/amazon.csv")
AUTO_TRAIN_ON_STARTUP = os.getenv("AUTO_TRAIN_ON_STARTUP", "false").lower() in ("true", "1", "yes")

engine: Optional[HybridRecommender] = None


# ───────────── Lifespan Context Manager ─────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("🚀 Starting Recommendation Service...")

    if os.path.exists(MODEL_PATH):
        try:
            logger.info("⚡ Loading pre-trained model from %s...", MODEL_PATH)
            engine = joblib.load(MODEL_PATH)
            logger.info("✅ Model loaded successfully!")
        except Exception as e:
            logger.error("❌ Failed to load model from %s: %s", MODEL_PATH, e, exc_info=True)
            engine = None
    elif AUTO_TRAIN_ON_STARTUP:
        try:
            logger.warning("⚠️ %s not found. AUTO_TRAIN_ON_STARTUP is enabled. Training from CSV...", MODEL_PATH)
            new_engine = HybridRecommender(csv_path=CSV_PATH)
            new_engine.train()
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            joblib.dump(new_engine, MODEL_PATH, compress=3)
            engine = new_engine
            logger.info("✅ Training completed and model saved to %s!", MODEL_PATH)
        except Exception as e:
            logger.error("❌ Startup model training failed: %s", e, exc_info=True)
            engine = None
    else:
        logger.warning(
            "⚠️ Model file %s not found and AUTO_TRAIN_ON_STARTUP is disabled. "
            "Server is running in degraded mode. Run 'python train.py' or call POST /api/recommendations/retrain.",
            MODEL_PATH
        )
        engine = None

    yield

    logger.info("🛑 Shutting down Recommendation Service...")


# ───────────────────── App & CORS ────────────────────────────
app = FastAPI(
    title="E-Commerce Recommendation Service",
    version="1.0.0",
    lifespan=lifespan
)

# Recommendation service is an internal backend API.
allowed_origins_env = os.getenv("CORS_ALLOWED_ORIGINS", "")
allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False if "*" in allowed_origins else True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ───────────── Engine Dependency ─────────────
def get_engine() -> HybridRecommender:
    """Dependency to ensure the recommendation engine is ready before serving requests."""
    if engine is None or not getattr(engine, "is_trained", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation model is not loaded or currently initializing."
        )
    return engine


# ───────────── DTOs ────────────────────────────
class TrackRequest(BaseModel):
    userId: str
    productId: str
    interactionType: str = "view"


class PagingMeta(BaseModel):
    totalElements: int
    totalPages: int
    pageNum: int
    pageSize: int


class PaginatedResponse(BaseModel):
    data: List[Dict[str, Any]]
    pagingMeta: PagingMeta


# ───────────── Helper for Paging Meta ───────────
def create_paging_meta(total_elements: int, page_num: int, page_size: int) -> PagingMeta:
    total_pages = (total_elements + page_size - 1) // page_size if page_size > 0 else 0
    return PagingMeta(
        totalElements=total_elements,
        totalPages=total_pages,
        pageNum=page_num,
        pageSize=page_size
    )


# ───────────── Health & Readiness Probes ─────────────

# Health & Readiness probe for AWS ALB, Docker, and Spring Boot
@app.get("/api/recommendations/health")
def health(response: Response):
    ready = engine is not None and getattr(engine, "is_trained", False)
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "degraded",
            "model_loaded": False,
            "message": "Model is not loaded. Train offline using train.py or trigger /retrain."
        }
    return {
        "status": "healthy",
        "model_loaded": True
    }


# 1) Content-Based: sản phẩm tương tự
@app.get(
    "/api/recommendations/similar/{product_id}",
    response_model=PaginatedResponse,
    dependencies=[Depends(verify_internal_token)]
)
def similar(
    product_id: str,
    limit: int = Query(10, ge=1, le=50),
    page: int = Query(1, ge=1),
    rec_engine: HybridRecommender = Depends(get_engine)
):
    results, total_elements = rec_engine.similar(product_id, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 2) Content-Based: tìm bằng text (tên / mô tả)
@app.get(
    "/api/recommendations/search",
    response_model=PaginatedResponse,
    dependencies=[Depends(verify_internal_token)]
)
def search(
    query: str,
    limit: int = Query(10, ge=1, le=50),
    page: int = Query(1, ge=1),
    rec_engine: HybridRecommender = Depends(get_engine)
):
    results, total_elements = rec_engine.similar_by_text(query, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 3) Collaborative: gợi ý cho user
@app.get(
    "/api/recommendations/user/{user_id}",
    response_model=PaginatedResponse,
    dependencies=[Depends(verify_internal_token)]
)
def for_user(
    user_id: str,
    limit: int = Query(10, ge=1, le=50),
    page: int = Query(1, ge=1),
    rec_engine: HybridRecommender = Depends(get_engine)
):
    results, total_elements = rec_engine.for_user(user_id, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 4) Hybrid: kết hợp cả 2
@app.get(
    "/api/recommendations/hybrid/{user_id}",
    response_model=PaginatedResponse,
    dependencies=[Depends(verify_internal_token)]
)
def hybrid(
    user_id: str,
    product_id: Optional[str] = None,
    limit: int = Query(10, ge=1, le=50),
    page: int = Query(1, ge=1),
    rec_engine: HybridRecommender = Depends(get_engine)
):
    results, total_elements = rec_engine.hybrid(user_id, product_id, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 5) Trending / Popular
@app.get(
    "/api/recommendations/trending",
    response_model=PaginatedResponse,
    dependencies=[Depends(verify_internal_token)]
)
def trending(
    limit: int = Query(10, ge=1, le=50),
    page: int = Query(1, ge=1),
    rec_engine: HybridRecommender = Depends(get_engine)
):
    results, total_elements = rec_engine.popular(limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 6) Theo danh mục
@app.get(
    "/api/recommendations/category/{category}",
    response_model=PaginatedResponse,
    dependencies=[Depends(verify_internal_token)]
)
def by_category(
    category: str,
    limit: int = Query(10, ge=1, le=50),
    page: int = Query(1, ge=1),
    rec_engine: HybridRecommender = Depends(get_engine)
):
    results, total_elements = rec_engine.by_category(category, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 7) Tracking hành vi
@app.post(
    "/api/recommendations/track",
    dependencies=[Depends(verify_internal_token)]
)
def track(req: TrackRequest, rec_engine: HybridRecommender = Depends(get_engine)):
    rec_engine.track(req.userId, req.productId, req.interactionType)
    return {"message": "tracked"}


# 8) Retrain (gọi khi cần và lưu lại file model - yêu cầu xác thực bảo mật)
@app.post(
    "/api/recommendations/retrain",
    dependencies=[Depends(verify_internal_token)]
)
def retrain():
    global engine
    logger.info("🔒 Authorized retrain request received. Starting retraining...")
    new_engine = HybridRecommender(csv_path=CSV_PATH)
    new_engine.train()
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(new_engine, MODEL_PATH, compress=3)
    engine = new_engine
    logger.info("Model retrained and saved to %s", MODEL_PATH)
    return {"message": "retrained and saved"}


# ───────────── Run ─────────────────────────────
if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
