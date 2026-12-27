# فایل: create_structure.py
import os
from pathlib import Path

def create_rag_structure(base_path="rag-system"):
    """ساختار کامل پروژه RAG را ایجاد می‌کند"""
    
    # پوشه‌های اصلی
    directories = [
        f"{base_path}/data/raw",
        f"{base_path}/data/processed",
        f"{base_path}/data/embeddings",
        f"{base_path}/src/core",
        f"{base_path}/src/models",
        f"{base_path}/src/api",
        f"{base_path}/src/utils",
        f"{base_path}/src/config",
        f"{base_path}/tests",
        f"{base_path}/docs",
        f"{base_path}/logs"
    ]
    
    # فایل‌های اصلی
    files = [
        # ریشه پروژه
        f"{base_path}/requirements.txt",
        f"{base_path}/requirements-dev.txt",
        f"{base_path}/Dockerfile",
        f"{base_path}/docker-compose.yml",
        f"{base_path}/.env.example",
        f"{base_path}/.gitignore",
        f"{base_path}/setup.py",
        f"{base_path}/README.md",
        f"{base_path}/main.py",          # اینجا در ریشه پروژه
        f"{base_path}/run.py",
        
        # src
        f"{base_path}/src/__init__.py",
        f"{base_path}/src/core/__init__.py",
        f"{base_path}/src/core/database.py",
        f"{base_path}/src/core/embedder.py",
        f"{base_path}/src/core/retriever.py",
        f"{base_path}/src/core/vector_store.py",
        f"{base_path}/src/api/__init__.py",
        f"{base_path}/src/api/endpoints.py",
        f"{base_path}/src/api/schemas.py",
        f"{base_path}/src/utils/__init__.py",
        f"{base_path}/src/utils/file_handler.py",
        f"{base_path}/src/utils/text_processor.py",
        f"{base_path}/src/utils/logger.py",
        f"{base_path}/src/config/__init__.py",
        f"{base_path}/src/config/settings.py",
        f"{base_path}/src/config/constants.py",
        
        # tests
        f"{base_path}/tests/__init__.py",
        f"{base_path}/tests/test_database.py",
        f"{base_path}/tests/test_embedder.py",
        f"{base_path}/tests/test_retriever.py",
        
        # docs
        f"{base_path}/docs/api.md",
        f"{base_path}/docs/setup.md",
        f"{base_path}/docs/architecture.md"
    ]
    
    # ایجاد پوشه‌ها
    print("📁 در حال ایجاد پوشه‌ها...")
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"  ✅ {dir_path}")
    
    # ایجاد فایل‌ها
    print("\n📄 در حال ایجاد فایل‌ها...")
    for file_path in files:
        Path(file_path).touch(exist_ok=True)
        print(f"  ✅ {file_path}")
    
    # ایجاد فایل‌های نگهدارنده (gitkeep)
    gitkeep_files = [
        f"{base_path}/data/raw/.gitkeep",
        f"{base_path}/data/processed/.gitkeep",
        f"{base_path}/data/embeddings/.gitkeep",
        f"{base_path}/src/models/.gitkeep"
    ]
    
    for gitkeep in gitkeep_files:
        with open(gitkeep, 'w') as f:
            f.write("# Keep this directory")
    
    print(f"\n🎉 ساختار پروژه در '{base_path}' ایجاد شد!")
    print(f"📍 فایل main.py در: {Path(base_path).absolute()}/main.py")
    
    return base_path

if __name__ == "__main__":
    create_rag_structure()