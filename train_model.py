
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score, 
    f1_score,
    classification_report
)
import joblib
import json
import os
import logging
from datetime import datetime
import re
import mlflow
import mlflow.sklearn
import boto3
from botocore.exceptions import ClientError
from config import *

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def init_s3_client():
    try:
        s3_client = boto3.client(
            's3',
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            endpoint_url=MLFLOW_S3_ENDPOINT_URL
        )
        logger.info("S3 клиент успешно инициализирован")
        return s3_client
    except Exception as e:
        logger.warning(f"Не удалось инициализировать S3 клиент: {e}")
        return None

def upload_to_s3(s3_client, local_path, s3_key):
    if not s3_client or not S3_BUCKET_NAME:
        logger.warning("S3 клиент или bucket не настроены, пропускаем загрузку")
        return False
    try:
        s3_client.upload_file(local_path, S3_BUCKET_NAME, s3_key)
        logger.info(f"✓ Файл загружен в S3: s3://{S3_BUCKET_NAME}/{s3_key}")
        return True
    except ClientError as e:
        logger.error(f"Ошибка загрузки в S3: {e}")
        return False

def init_mlflow():
    if MLFLOW_TRACKING_URI:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        logger.info(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    else:
        mlflow.set_tracking_uri("file:./mlruns")
        logger.info("MLflow tracking URI: локальное хранилище (./mlruns)")
    
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    logger.info(f"MLflow эксперимент: {MLFLOW_EXPERIMENT_NAME}")

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = text.lower().strip()
    return text

def load_data(path):
    logger.info(f"Загрузка данных из {path}...")
    df = pd.read_parquet(path, engine='pyarrow')
    df = df.fillna("")
    logger.info(f"Загружено {len(df)} записей")
    return df

def preprocess_data(df):
    logger.info("Предобработка данных...")
    
    df["full_text"] = df.apply(
        lambda row: " ".join([
            str(row["name"]),
            str(row["description"]),
            str(row["model"]),
            str(row["type_prefix"]),
            str(row["vendor"])
        ]), axis=1
    )
    
    df["full_text"] = df["full_text"].apply(clean_text)
    
    return df

def create_pipeline():
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=1500,
            ngram_range=(1, 1),
            min_df=5,
            max_df=0.9,
            sublinear_tf=True,
            strip_accents='unicode',
        )),
        ('clf', LogisticRegression(
            random_state=42,
            max_iter=300,
            C=1.0,
            class_weight='balanced',
            solver='lbfgs',
            n_jobs=-1
        ))
    ])
    return pipeline

def train_model(df_train, df_test):
    logger.info("ОБУЧЕНИЕ МОДЕЛИ")
    
    X_full = df_train["full_text"]
    y_full = df_train["category_ind"]
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.2, random_state=42
    )
    
    X_test = df_test["full_text"]
    
    logger.info(f"Размер обучающей выборки: {len(X_train)}")
    logger.info(f"Размер валидационной выборки: {len(X_val)}")
    logger.info(f"Размер тестовой выборки для предсказания: {len(X_test)}")
    logger.info(f"Количество классов: {y_full.nunique()}")
    
    params = {
        "max_features": 1500,
        "ngram_range": "(1, 1)",
        "min_df": 5,
        "max_df": 0.9,
        "sublinear_tf": True,
        "max_iter": 300,
        "C": 1.0,
        "class_weight": "balanced",
        "solver": "lbfgs",
        "random_state": 42
    }
    
    mlflow.log_params(params)
    mlflow.log_param("train_samples", len(X_train))
    mlflow.log_param("val_samples", len(X_val))
    mlflow.log_param("test_samples", len(X_test))
    mlflow.log_param("n_classes", y_full.nunique())
    
    pipeline = create_pipeline()
    
    cv_scores = cross_val_score(pipeline, X_full, y_full, cv=3, 
                                 scoring='accuracy', n_jobs=-1, verbose=1)
    logger.info(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    mlflow.log_metric("cv_accuracy_mean", cv_scores.mean())
    mlflow.log_metric("cv_accuracy_std", cv_scores.std())
    
    logger.info("Обучение модели на train части...")
    pipeline.fit(X_train, y_train)
    
    logger.info("Оценка на validation наборе")
    y_val_pred = pipeline.predict(X_val)
    
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_f1 = f1_score(y_val, y_val_pred, average='weighted', zero_division=0)
    
    logger.info(f"Validation Accuracy: {val_accuracy:.4f}")
    logger.info(f"Validation F1-score: {val_f1:.4f}")
    
    mlflow.log_metric("val_accuracy", val_accuracy)
    mlflow.log_metric("val_f1", val_f1)
    
    logger.info("Отчет по классам (validation)")
    report = classification_report(y_val, y_val_pred, zero_division=0)
    logger.info("\n" + report)
    
    logger.info("Переобучение на полном train датасете...")
    pipeline.fit(X_full, y_full)
    
    logger.info("Создание предсказаний для test датасета...")
    y_test_pred = pipeline.predict(X_test)
    
    submission = pd.DataFrame({
        'ID': range(len(y_test_pred)),
        'category_ind': y_test_pred
    })
    submission_path = "submission.csv"
    submission.to_csv(submission_path, index=False)
    logger.info(f"✓ Submission сохранен в {submission_path}")
    
    try:
        mlflow.log_artifact(submission_path)
        logger.info("✓ Submission залогирован в MLflow")
    except Exception as e:
        logger.warning(f"⚠ Не удалось загрузить submission в MLflow: {e}")
    
    label_counts = df_train['category_ind'].value_counts().to_dict()
    label_counts_path = "dataset_label_counts.json"
    with open(label_counts_path, "w") as f:
        import json
        json.dump({str(k): int(v) for k, v in label_counts.items()}, f, indent=2)
    
    try:
        mlflow.log_artifact(label_counts_path)
        logger.info("✓ Label counts залогированы в MLflow")
    except Exception as e:
        logger.warning(f"⚠ Не удалось загрузить label counts в MLflow: {e}")
    
    metrics = {
        "timestamp": datetime.now().isoformat(),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "n_classes": int(y_full.nunique()),
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "val_accuracy": float(val_accuracy),
        "val_f1": float(val_f1)
    }
    
    try:
        mlflow.sklearn.log_model(pipeline, "model")
        logger.info("✓ Модель залогирована в MLflow")
    except Exception as e:
        logger.warning(f"⚠ Не удалось загрузить модель в MLflow: {e}")
    
    return pipeline, metrics

def save_model(model, model_path, metrics, metrics_path, s3_client=None):
    logger.info("Сохранение модели и метрик")
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    logger.info(f"Сохранение модели в {model_path}...")
    joblib.dump(model, model_path)
    logger.info("✓ Модель успешно сохранена")
    
    logger.info(f"Сохранение метрик в {metrics_path}...")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info("✓ Метрики успешно сохранены")
    
    try:
        mlflow.log_artifact(model_path)
        mlflow.log_artifact(metrics_path)
        logger.info("✓ Артефакты залогированы в MLflow")
    except Exception as e:
        logger.warning(f"⚠ Не удалось загрузить артефакты в MLflow: {e}")
    
    if s3_client:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        model_s3_key = f"models/text_classifier_{timestamp}.joblib"
        metrics_s3_key = f"metrics/metrics_{timestamp}.json"
        
        upload_to_s3(s3_client, model_path, model_s3_key)
        upload_to_s3(s3_client, metrics_path, metrics_s3_key)

if __name__ == "__main__":
    logger.info("Обучение классификатора текстов")

    init_mlflow()
    s3_client = init_s3_client()
    
    df_train = load_data(DATA_TRAIN_PATH)
    df_test = load_data(DATA_TEST_PATH)
    
    df_train = preprocess_data(df_train)
    df_test = preprocess_data(df_test)
    
    with mlflow.start_run():
        logger.info("MLflow run запущен")
        
        mlflow.set_tag("model_type", "text_classifier")
        mlflow.set_tag("algorithm", "LogisticRegression + TF-IDF")
        
        model_pipeline, metrics = train_model(df_train, df_test)
        
        save_model(model_pipeline, MODEL_PATH, metrics, METRICS_PATH, s3_client)
        
        logger.info(f"MLflow run ID: {mlflow.active_run().info.run_id}")
    
    logger.info("ЗАВЕРШЕНО УСПЕШНО!")
