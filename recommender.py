import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import logging

logger = logging.getLogger(__name__)


# ================================================================
# 1) CONTENT-BASED FILTERING  (TF-IDF + Cosine Similarity)
# ================================================================
class ContentBasedRecommender:
    """
    Gợi ý dựa trên đặc điểm sản phẩm:
      - Tên sản phẩm
      - Danh mục
      - Mô tả (about_product)
    Sử dụng TF-IDF để vector hoá text, rồi tính Cosine Similarity.
    → Giải quyết Cold-Start cho sản phẩm mới (chỉ cần có mô tả).
    """

    def __init__(self):
        self.tfidf = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.products_df = None
        self.id_to_idx = {}

    def fit(self, products_df: pd.DataFrame):
        self.products_df = products_df.reset_index(drop=True)
        self.id_to_idx = {pid: idx for idx, pid in enumerate(self.products_df["product_id"])}

        # Gộp các trường text thành 1 chuỗi
        self.products_df["_text"] = (
                self.products_df["product_name"].fillna("") + " " +
                self.products_df["category"].fillna("").str.replace("|", " ", regex=False) + " " +
                self.products_df["about_product"].fillna("")
        )

        self.tfidf = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf.fit_transform(self.products_df["_text"])
        self.cosine_sim = cosine_similarity(self.tfidf_matrix)
        logger.info("Content-Based model trained on %d products", len(self.products_df))

    # ---------- gợi ý theo product_id (đã thêm phân trang) ----------
    def recommend(self, product_id: str, limit: int = 10, page: int = 1):
        if product_id not in self.id_to_idx:
            return [], 0

        idx = self.id_to_idx[product_id]
        scores = list(enumerate(self.cosine_sim[idx]))

        # Sort desc, bỏ qua chính nó (item đầu tiên là chính nó với score=1.0)
        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:]
        total_count = len(sorted_scores)

        # Áp dụng phân trang
        offset = (page - 1) * limit
        paginated = sorted_scores[offset: offset + limit]

        return [self._to_dict(i, s) for i, s in paginated], total_count

    # ---------- gợi ý theo đoạn text tự do (đã thêm phân trang) ----------
    def recommend_by_text(self, query: str, limit: int = 10, page: int = 1):
        if self.tfidf is None: return [], 0

        vec = self.tfidf.transform([query])
        scores = cosine_similarity(vec, self.tfidf_matrix).flatten()

        # Lấy index giảm dần của các score > 0
        top_indices = scores.argsort()[::-1]
        valid_indices = [i for i in top_indices if scores[i] > 0]
        total_count = len(valid_indices)

        # Áp dụng phân trang
        offset = (page - 1) * limit
        paginated_indices = valid_indices[offset: offset + limit]

        return [self._to_dict(i, scores[i]) for i in paginated_indices], total_count

    def _to_dict(self, idx, score):
        p = self.products_df.iloc[idx]
        return {
            "productId": p["product_id"],
            "productName": p["product_name"],
            "category": p["category"],
            "discountedPrice": float(p["discounted_price"]),
            "actualPrice": float(p["actual_price"]),
            "rating": float(p["rating"]),
            "ratingCount": int(p["rating_count"]),
            "imgLink": p["img_link"],
            "similarityScore": round(float(score), 4),
            "type": "content_based",
        }


# ================================================================
# 2) COLLABORATIVE FILTERING (SVD – Matrix Factorization)
# ================================================================
class CollaborativeRecommender:
    """
    Gợi ý dựa trên hành vi cộng đồng (user ↔ product ↔ rating).
    Sử dụng SVD (Singular Value Decomposition) từ thư viện Surprise.
    """

    def __init__(self):
        self.model = None
        self.ratings_df = None
        self.products_df = None
        self.user_rated = {}

    def fit(self, ratings_df: pd.DataFrame, products_df: pd.DataFrame):
        from surprise import Dataset, Reader, SVD
        self.ratings_df = ratings_df.copy()
        self.products_df = products_df

        if ratings_df.empty: return

        # Xây mapping user đã rate product nào
        for _, r in ratings_df.iterrows():
            self.user_rated.setdefault(r["user_id"], set()).add(r["product_id"])

        reader = Reader(rating_scale=(1.0, 5.0))
        data = Dataset.load_from_df(ratings_df[["user_id", "product_id", "rating"]], reader)
        trainset = data.build_full_trainset()

        self.model = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)
        self.model.fit(trainset)
        logger.info("Collaborative model trained on %d ratings", len(ratings_df))

    # ---------- gợi ý cho user ----------
    def recommend(self, user_id: str, limit: int = 10, page: int = 1):
        if self.model is None: return [], 0

        rated = self.user_rated.get(user_id, set())
        preds = []

        # Dự đoán rating cho tất cả sản phẩm user chưa mua
        for _, p in self.products_df.iterrows():
            pid = p["product_id"]
            if pid not in rated:
                est = self.model.predict(user_id, pid).est
                preds.append({
                    "productId": pid,
                    "productName": p["product_name"],
                    "category": p["category"],
                    "discountedPrice": float(p["discounted_price"]),
                    "actualPrice": float(p["actual_price"]),
                    "rating": float(p["rating"]),
                    "ratingCount": int(p["rating_count"]),
                    "imgLink": p["img_link"],
                    "predictedRating": round(est, 2),
                    "type": "collaborative",
                })

        preds.sort(key=lambda x: x["predictedRating"], reverse=True)
        total_count = len(preds)

        # Áp dụng phân trang
        offset = (page - 1) * limit
        return preds[offset: offset + limit], total_count

    def add_rating(self, user_id: str, product_id: str, rating: float):
        """Thêm rating mới (implicit / explicit) để retrain sau."""
        new = pd.DataFrame([{"user_id": str(user_id), "product_id": product_id, "rating": rating}])
        self.ratings_df = pd.concat([self.ratings_df, new], ignore_index=True)
        self.user_rated.setdefault(str(user_id), set()).add(product_id)


# ================================================================
# 3) HYBRID RECOMMENDER (Kết hợp + Logic Backfill)
# ================================================================
class HybridRecommender:
    """
    - Content-Based  → sản phẩm tương tự  (cold-start friendly)
    - Collaborative   → gợi ý cá nhân hoá  (dựa trên cộng đồng)
    - Hybrid          → trộn 2 kết quả và lấp đầy bằng sản phẩm phổ biến.
    """

    def __init__(self, csv_path: str = "data/amazon.csv"):
        self.csv_path = csv_path
        self.cb = ContentBasedRecommender()
        self.cf = CollaborativeRecommender()
        self.products_df: pd.DataFrame = None
        self.ratings_df: pd.DataFrame = None
        self.is_trained = False

    # ----- load & clean CSV -----
    def _load(self):
        df = pd.read_csv(self.csv_path)

        def clean_price(x):
            if pd.isna(x): return 0.0
            return float(re.sub(r"[₹,]", "", str(x)))

        df["discounted_price"] = df["discounted_price"].apply(clean_price)
        df["actual_price"] = df["actual_price"].apply(clean_price)
        df["discount_percentage"] = df["discount_percentage"].apply(
            lambda x: float(str(x).replace("%", "").strip()) if pd.notna(x) else 0)
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0)
        df["rating_count"] = df["rating_count"].apply(lambda x: int(re.sub(r"[,.]", "", str(x))) if pd.notna(x) else 0)
        for col in ("about_product", "img_link", "category", "product_name"):
            df[col] = df[col].fillna("")

        self.products_df = df.drop_duplicates(subset="product_id").reset_index(drop=True)

        # Tạo user-product-rating giả lập từ cột user_id
        rows = []
        for _, r in df.iterrows():
            uids = str(r.get("user_id", ""))
            if uids in ("nan", ""): continue
            base = r["rating"] if r["rating"] > 0 else 3.0
            for uid in uids.split("|"):
                uid = uid.strip()
                if uid:
                    rows.append({
                        "user_id": uid,
                        "product_id": r["product_id"],
                        "rating": round(np.clip(base + np.random.normal(0, 0.5), 1, 5), 1),
                    })
        self.ratings_df = pd.DataFrame(rows).drop_duplicates(subset=["user_id", "product_id"],
                                                             keep="first").reset_index(drop=True)
        logger.info("Loaded %d products, %d ratings", len(self.products_df), len(self.ratings_df))

    # ----- train -----
    def train(self):
        self._load()
        self.cb.fit(self.products_df)
        self.cf.fit(self.ratings_df, self.products_df)
        self.is_trained = True
        logger.info("All models trained ✔")

    # ----- public APIs (đã thêm phân trang) -----
    def similar(self, product_id, limit=10, page=1):
        return self.cb.recommend(product_id, limit, page)

    def similar_by_text(self, query, limit=10, page=1):
        return self.cb.recommend_by_text(query, limit, page)

    def for_user(self, user_id, limit=10, page=1):
        res, count = self.cf.recommend(str(user_id), limit, page)
        # Fallback về Popular nếu CF chưa có dữ liệu cho user này
        if not res and count == 0:
            return self.popular(limit, page)
        return res, count

    def hybrid(self, user_id, product_id=None, limit=10, page=1, w_cb=0.4, w_cf=0.6):
        bucket = {}

        CANDIDATE_SIZE = 200

        cf_list, _ = self.cf.recommend(str(user_id), limit=CANDIDATE_SIZE, page=1)
        for i, r in enumerate(cf_list):
            pid = r["productId"]
            bucket[pid] = {**r, "score": w_cf * (1 - i / max(len(cf_list), 1)), "type": "hybrid_cf"}

        if product_id:
            cb_list, _ = self.cb.recommend(product_id, limit=CANDIDATE_SIZE, page=1)
            for i, r in enumerate(cb_list):
                pid = r["productId"]
                s = w_cb * (1 - i / max(len(cb_list), 1))
                if pid in bucket:
                    bucket[pid]["score"] += s
                    bucket[pid]["type"] = "hybrid_mixed"
                else:
                    bucket[pid] = {**r, "score": s, "type": "hybrid_cb"}

        # 2. Sắp xếp lại theo điểm tổng
        sorted_hybrid = sorted(bucket.values(), key=lambda x: x["score"], reverse=True)

        # 3. BACKFILL (Lấp đầy bằng Popular Items)
        needed_count = (page * limit) + limit
        if len(sorted_hybrid) < needed_count:
            popular_items, _ = self.popular(limit=1000, page=1)
            existing_ids = set(bucket.keys())
            for item in popular_items:
                if item["productId"] not in existing_ids:
                    item_copy = item.copy()
                    item_copy["score"] = 0.0  # Score thấp để nằm dưới
                    item_copy["type"] = "hybrid_popular"
                    sorted_hybrid.append(item_copy)
                    existing_ids.add(item["productId"])

        total_count = len(sorted_hybrid)

        # 4. Phân trang
        offset = (page - 1) * limit
        return sorted_hybrid[offset: offset + limit], total_count

    def popular(self, limit=10, page=1):
        if self.products_df is None: return [], 0

        # Sort toàn bộ theo rating count
        top = self.products_df.nlargest(len(self.products_df), ["rating_count", "rating"])
        total_count = len(top)

        offset = (page - 1) * limit
        paginated = top.iloc[offset: offset + limit]

        results = [
            {
                "productId": p["product_id"],
                "productName": p["product_name"],
                "category": p["category"],
                "discountedPrice": float(p["discounted_price"]),
                "actualPrice": float(p["actual_price"]),
                "rating": float(p["rating"]),
                "ratingCount": int(p["rating_count"]),
                "imgLink": p["img_link"],
                "type": "popular",
            }
            for _, p in paginated.iterrows()
        ]
        return results, total_count

    def by_category(self, category, limit=10, page=1):
        if self.products_df is None: return [], 0

        mask = self.products_df["category"].str.contains(category, case=False, na=False)
        all_cat = self.products_df[mask].nlargest(mask.sum(), ["rating", "rating_count"])
        total_count = len(all_cat)

        offset = (page - 1) * limit
        paginated = all_cat.iloc[offset: offset + limit]

        results = [
            {
                "productId": p["product_id"],
                "productName": p["product_name"],
                "category": p["category"],
                "discountedPrice": float(p["discounted_price"]),
                "actualPrice": float(p["actual_price"]),
                "rating": float(p["rating"]),
                "ratingCount": int(p["rating_count"]),
                "imgLink": p["img_link"],
                "type": "category",
            }
            for _, p in paginated.iterrows()
        ]
        return results, total_count

    def track(self, user_id, product_id, interaction_type="view"):
        """Ghi nhận hành vi ngầm của user để sau này retrain."""
        implicit = {"view": 3.0, "click": 3.5, "cart": 4.0, "wishlist": 4.0, "purchase": 5.0}
        self.cf.add_rating(str(user_id), product_id, implicit.get(interaction_type, 3.0))