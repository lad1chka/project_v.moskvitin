# Product Category Prediction Service

Микросервис для автоматической классификации товаров по категориям на основе текстовых описаний с использованием машинного обучения.

---

### Использованные инструменты

**REST API** для получения предсказаний в реальном времени  
**MLflow** для трекинга экспериментов и версионирования моделей  
**S3** (MinIO) для артефактов  
**Docker** контейнеризация для простого деплоя  
**Автоматическое логирование** метрик и параметров модели

---

### Текущая реализация

| Технология | Описание |
|-----------|----------|
| TF-IDF + Logistic Regression | Базовая модель классификации на текстовых признаках |
| Flask + uv | RESTful API для inference |
| MLflow | Отслеживание экспериментов и метрик |
| MinIO (S3) | Хранение моделей и артефактов |
| Docker Compose | Управление контейнерами |

---

## Запуск

### Запуск всех сервисов

```bash
# 1. Создать .env файл
cp env.example .env

# 2. Запустить все сервисы
docker-compose up -d

# Это запустит:
# - Flask API на порту **5000**
# - MLflow UI на порту **5001**

```

### Тестирование API

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://example.com/product/123",
    "texts": {
      "name": "Мягкая Кровать Орматек Como",
      "description": "Мягкая кровать с каретной пиковкой в изголовье",
      "model": "Кровать Como (Veda) 4",
      "type_prefix": "Кровать",
      "vendor": "Орматек"
    },
    "image_url": "http://example.com/image.jpg"
  }'
```

**Ожидаемый ответ:**
```json
{
  "category_ind": 42
}
```

---

## Установка и настройка

### 1. Настройка env

Создайте файл `.env` на основе `env.example`:

```bash
cp env.example .env
```

**Структура .env файла:**

```env
# AWS/S3 Credentials (для MinIO или AWS S3)
AWS_ACCESS_KEY_ID=your_access_key_id
AWS_SECRET_ACCESS_KEY=your_secret_access_key
S3_BUCKET_NAME=v.moskvitin
MLFLOW_S3_ENDPOINT_URL=https://minio.v-efimov.tech

# MLflow Configuration
MLFLOW_TRACKING_URI=http://localhost:5001
MLFLOW_EXPERIMENT_NAME=text-classifier

# Service Configuration
SERVICE_PORT=5000
```

### 2. Запуск инфраструктуры

#### Вариант A: Все сервисы (рекомендуется)

```bash
docker-compose up -d
```
#### Вариант B: Только MLOps инфраструктура

```bash
docker-compose up -d mlflow
```

#### Вариант C: Только Flask API

```bash
docker-compose up -d predictor
```

### 3. Проверка работы сервисов

```bash
# Flask API
curl http://localhost:5000/health

# MLflow
http://localhost:5001

# Просмотр логов
docker-compose logs -f predictor
docker-compose logs -f mlflow
```

---

## Структура проекта

```
project_v.moskvitin/
├── app/                              # Flask API приложение
│   ├── __init__.py
│   └── main.py                       # Главный файл API
│
├── data/                             # Данные для обучения
│   ├── train.parquet.snappy
│   ├── test.parquet.snappy
│   └── tree.csv
│
├── model/                            # Обученные модели
│   ├── text_classifier_pipeline.joblib  # Сериализованный sklearn pipeline
│   └── metrics.json                  # Метрики последнего обучения
│
├── mlruns/                           # MLflow tracking data
│   └── mlflow.db                     # SQLite backend для MLflow
│
├── mlartifacts/                      # MLflow artifacts (локальное хранилище)
│
├── config.py                         # Конфигурация проекта
├── train_model.py                    # Скрипт обучения модели
│
├── Dockerfile                        # Multi-stage build для Flask API
├── docker-compose.yml                # docker-compose
├── .dockerignore                     # Исключения для Docker build
│
├── pyproject.toml                    # UV project configuration
├── uv.lock                           # Locked dependencies
│
├── env.example                       # Шаблон переменных окружения
├── README.md                         # Документация проекта
```

---

#### `GET /health`

Проверка работоспособности сервиса.

**Response:**
```json
{
  "status": "healthy"
}
```

---

#### `GET /categories`

Получение словаря всех категорий.

**Response:**
```json
{
  "0": "Мебель > Кровати",
  "1": "Электроника > Телефоны",
  ...
}
```
---

#### Запуск обучения модели

```bash
uv run python train_model.py
```

---

## 📊 MLflow

### Что логируется в MLflow

| Категория | Данные | Описание |
|-----------|--------|----------|
| **Parameters** | `max_features`, `ngram_range`, `C`, `solver`, etc. | Гиперпараметры модели |
| **Metrics** | `cv_accuracy_mean`, `cv_accuracy_std`, `val_accuracy`, `val_f1` | Метрики качества |
| **Artifacts** | `model/`, `metrics.json`, `submission.csv` | Файлы модели и результатов |
| **Tags** | `model_type`, `algorithm` | Метаданные эксперимента |

---

### Что сделано сейчас

- Базовая модель классификации (TF-IDF + LogReg)
- Flask REST API
- MLflow трекинг
- Docker контейнеризация
- S3 интеграция (MinIO)
