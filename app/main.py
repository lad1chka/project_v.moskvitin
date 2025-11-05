
import os
import json
import csv
import logging
from pathlib import Path
from flask import Flask, request, jsonify
import joblib
import requests
from io import BytesIO
from PIL import Image
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / "model" / "text_classifier_pipeline.joblib"
TREE_PATH = BASE_DIR / "data" / "tree.csv"

model_pipeline = None
category_tree = {}

def load_model():
    global model_pipeline
    try:
        if MODEL_PATH.exists():
            model_pipeline = joblib.load(str(MODEL_PATH))
            logger.info(f"Модель успешно загружена из {MODEL_PATH}")
        else:
            logger.error(f"Файл модели не найден: {MODEL_PATH}")
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    except Exception as e:
        logger.error(f"Ошибка при загрузке модели: {e}")
        raise

def load_category_tree():
    global category_tree
    try:
        with open(TREE_PATH, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                category_ind = row['category_ind']
                category_name = row['category']
                category_tree[category_ind] = category_name
        logger.info(f"Дерево категорий загружено из {TREE_PATH}")
    except Exception as e:
        logger.error(f"Ошибка при загрузке дерева категорий: {e}")
        raise

def preprocess_text(texts_dict):
    text_parts = []
    for key in ["name", "description", "model", "type_prefix", "vendor"]:
        value = texts_dict.get(key, "")
        if value:
            text_parts.append(str(value))
    return " ".join(text_parts)

def predict_category(full_text):
    try:
        prediction = model_pipeline.predict([full_text])[0]
        logger.info(f"Предсказание категории: {prediction}")
        return int(prediction)
    except Exception as e:
        logger.error(f"Ошибка при предсказании: {e}")
        available_categories = list(category_tree.keys())
        if available_categories:
            return int(available_categories[0])
        return 0

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Empty request body"}), 400
        url = data.get("url", "")
        texts = data.get("texts", {})
        image_url = data.get("image_url", "")
        logger.info(f"Получен запрос: URL={url}, texts={texts}, image_url={image_url}")
        if not texts:
            return jsonify({"error": "Missing 'texts' field"}), 400
        full_text = preprocess_text(texts)

        if not full_text.strip():
            logger.warning("Пустой текст после предобработки")
            return jsonify({"error": "No text content to process"}), 400

        category_ind = predict_category(full_text)

        response = {"category_ind": category_ind}

        logger.info(f"Ответ: {response}")
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"Ошибка в обработке запроса: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route("/categories", methods=["GET"])
def get_categories():
    if category_tree:
        return jsonify(category_tree), 200
    return jsonify({"error": "Category tree not loaded"}), 500

if __name__ == "__main__":
    load_model()
    load_category_tree()
    
    port = int(os.environ.get("SERVICE_PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
