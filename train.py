"""
Offline Model Training Script
Chạy: python train.py
Tạo ra file: models/recommender_model.pkl
"""

import os
import logging
import joblib
from recommender import HybridRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CSV_PATH = os.getenv("CSV_PATH", "data/amazon.csv")
MODEL_OUTPUT_PATH = "models/recommender_model.pkl"


def train_and_save():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {CSV_PATH}")

    os.makedirs("models", exist_ok=True)
    logger.info("⏳ Training recommendation models from %s...", CSV_PATH)

    engine = HybridRecommender(csv_path=CSV_PATH)
    engine.train()

    logger.info("💾 Saving model to %s...", MODEL_OUTPUT_PATH)
    joblib.dump(engine, MODEL_OUTPUT_PATH, compress=3)
    logger.info("✅ Model successfully trained and saved!")


if __name__ == "__main__":
    train_and_save()