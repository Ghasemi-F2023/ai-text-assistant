import os
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel

class DatabaseConfig(BaseModel):
    """تنظیمات پایگاه داده"""
    url: str = "sqlite:///./data/rag_database.db"
    pool_size: int = 10
    echo: bool = False

class EmbeddingConfig(BaseModel):
    """تنظیمات مدل embedding"""
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    dimension: int = 384
    device: str = "cpu"
    max_length: int = 512

class VectorStoreConfig(BaseModel):
    """تنظیمات ذخیره‌سازی بردارها"""
    faiss_index_path: str = "./data/embeddings/faiss_index.bin"
    faiss_mapping_path: str = "./data/embeddings/mapping.pkl"
    similarity_threshold: float = 0.65

class APIConfig(BaseModel):
    """تنظیمات API"""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    reload: bool = True
    cors_origins: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

class Config:
    """کلاس اصلی تنظیمات"""
    
    # مسیرها
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "src" / "models"
    
    # تنظیمات بخش‌های مختلف
    database: DatabaseConfig = DatabaseConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    api: APIConfig = APIConfig()
    
    # تنظیمات جستجو
    top_k_results: int = 10
    chunk_size: int = 500
    chunk_overlap: int = 50
    
    # تنظیمات زبان فارسی
    language: str = "fa"
    persian_stopwords: List[str] = [
        "در", "با", "و", "به", "از", "که", "این", "است", "را", "برای",
        "تا", "یا", "هم", "یک", "ما", "شما", "آن", "همه", "هر", "بود"
    ]
    
    def __init__(self):
        """ایجاد پوشه‌های مورد نیاز"""
        self._create_directories()
    
    def _create_directories(self):
        """ایجاد پوشه‌های سیستمی"""
        directories = [
            self.DATA_DIR,
            self.DATA_DIR / "raw",
            self.DATA_DIR / "processed",
            self.DATA_DIR / "embeddings",
            self.MODELS_DIR,
            self.BASE_DIR / "logs"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @property
    def database_path(self) -> Path:
        """مسیر فایل پایگاه داده SQLite"""
        return self.DATA_DIR / "rag_database.db"

# ایجاد نمونه تنظیمات
settings = Config()

print(f"✅ تنظیمات سیستم بارگذاری شد")
print(f"📁 مسیر اصلی: {settings.BASE_DIR}")
print(f"🎯 مدل: {settings.embedding.model_name}")

وضیحات:
fastapi و uvicorn برای راه‌اندازی سرور.

aiofiles برای خواندن/نوشتن فایل به صورت async.

numpy برای عملیات عددی.

pydantic برای مدل‌های داده.

python-multipart برای آپلود فایل.

qdrant-client برای اتصال به Qdrant.

FlagEmbedding برای مدل‌های bge-m3 و reranker.

sentence-transformers برای embedding (در صورت نیاز به مدل‌های دیگر).

faiss-cpu برای ذخیره‌سازی برداری در حالت محلی.

pypdf, pdfplumber, python-docx برای استخراج متن از فرمت‌های مختلف.

hazm برای نرمال‌سازی و توکن‌بندی فارسی.

PyYAML برای فایل‌های تنظیمات.

pandas, lxml, tabulate برای کار با جداول و تبدیل به Markdown.

tiktoken برای شمارش توکن‌ها.

pytesseract, pdf2image, Pillow برای OCR اسناد تصویری.

PyMuPDF برای استخراج پیشرفته متن از PDF (به خصوص متون فارسی).

torch به عنوان وابستگی FlagEmbedding و sentence-transformers.

نکته: برای نصب torch می‌توانید از pip install torch یا اگر GPU ندارید pip install torch --index-url https://download.pytorch.org/whl/cpu استفاده کنید.

