"""
Recommendation Microservice – FastAPI
Chạy: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import logging
import joblib
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from recommender import HybridRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ───────────────────── App ─────────────────────
app = FastAPI(title="E-Commerce Recommendation Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/recommender_model.pkl")
CSV_PATH = os.getenv("CSV_PATH", "data/amazon.csv")
engine: Optional[HybridRecommender] = None


# ───────────── Startup: load models ────────────
@app.on_event("startup")
async def startup():
    global engine
    if os.path.exists(MODEL_PATH):
        logger.info("⚡ Loading pre-trained model from %s...", MODEL_PATH)
        engine = joblib.load(MODEL_PATH)
        logger.info("✅ Model loaded in < 0.1s!")
    else:
        logger.warning("⚠️ %s not found. Training from CSV on startup (fallback)...", MODEL_PATH)
        engine = HybridRecommender(csv_path=CSV_PATH)
        engine.train()
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(engine, MODEL_PATH, compress=3)
        logger.info("✅ Training completed and saved to disk!")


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


# ───────────── Endpoints ───────────────────────

@app.get("/api/recommendations/health")
def health():
    return {
        "status": "healthy",
        "products": len(engine.products_df) if engine and engine.products_df is not None else 0,
        "ratings": len(engine.ratings_df) if engine and engine.ratings_df is not None else 0,
    }


# 1) Content-Based: sản phẩm tương tự
@app.get("/api/recommendations/similar/{product_id}", response_model=PaginatedResponse)
def similar(product_id: str, limit: int = Query(10, ge=1, le=50), page: int = Query(1, ge=1)):
    results, total_elements = engine.similar(product_id, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 2) Content-Based: tìm bằng text (tên / mô tả)
@app.get("/api/recommendations/search", response_model=PaginatedResponse)
def search(query: str, limit: int = Query(10, ge=1, le=50), page: int = Query(1, ge=1)):
    results, total_elements = engine.similar_by_text(query, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 3) Collaborative: gợi ý cho user
@app.get("/api/recommendations/user/{user_id}", response_model=PaginatedResponse)
def for_user(user_id: str, limit: int = Query(10, ge=1, le=50), page: int = Query(1, ge=1)):
    results, total_elements = engine.for_user(user_id, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 4) Hybrid: kết hợp cả 2
@app.get("/api/recommendations/hybrid/{user_id}", response_model=PaginatedResponse)
def hybrid(
    user_id: str,
    product_id: Optional[str] = None,
    limit: int = Query(10, ge=1, le=50),
    page: int = Query(1, ge=1),
):
    results, total_elements = engine.hybrid(user_id, product_id, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 5) Trending / Popular
@app.get("/api/recommendations/trending", response_model=PaginatedResponse)
def trending(limit: int = Query(10, ge=1, le=50), page: int = Query(1, ge=1)):
    results, total_elements = engine.popular(limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 6) Theo danh mục
@app.get("/api/recommendations/category/{category}", response_model=PaginatedResponse)
def by_category(category: str, limit: int = Query(10, ge=1, le=50), page: int = Query(1, ge=1)):
    results, total_elements = engine.by_category(category, limit=limit, page=page)
    paging_meta = create_paging_meta(total_elements, page, limit)
    return PaginatedResponse(data=results, pagingMeta=paging_meta)


# 7) Tracking hành vi
@app.post("/api/recommendations/track")
def track(req: TrackRequest):
    engine.track(req.userId, req.productId, req.interactionType)
    return {"message": "tracked"}


# 8) Retrain (gọi khi cần và lưu lại file model)
@app.post("/api/recommendations/retrain")
def retrain():
    engine.train()
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(engine, MODEL_PATH, compress=3)
    logger.info("Model retrained and saved to %s", MODEL_PATH)
    return {"message": "retrained and saved"}


# ───────────── Run ─────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)