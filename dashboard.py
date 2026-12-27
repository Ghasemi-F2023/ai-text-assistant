#!/usr/bin/env python3
# dashboard.py - Final version with smart gate and greeting detection
# Firefighting Document Management System - Kashan
# Last update: 1404/12/05

import os
import sys
import json
import asyncio
import shutil
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
from concurrent.futures import ThreadPoolExecutor


import numpy as np

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import aiofiles
import unicodedata
import gc

# ===== Import separated service modules =====
from status_manager import SQLiteStatus
from file_service import FileService
from llama_service import LocalLLMEngine
from intent_router import detect_intent, get_greeting_response, get_thanks_response, get_smalltalk_response

# ------------------------------------------------------------
# Logging configuration
# ------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('dashboard.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

def standardize_response(resp: dict) -> dict:
    if "sources" in resp and "citations" not in resp:
        resp["citations"] = resp.pop("sources")
    if "citations" not in resp:
        resp["citations"] = []
    if "answer" not in resp:
        resp["answer"] = "No answer received."
    conf = resp.get("confidence")
    if conf is None:
        resp["confidence"] = 0
    else:
        try:
            conf_float = float(conf)
            if 0 <= conf_float <= 1:
                resp["confidence"] = round(conf_float * 100)
            else:
                resp["confidence"] = max(0, min(100, round(conf_float)))
        except (ValueError, TypeError):
            resp["confidence"] = 0
    if "escalate" not in resp:
        resp["escalate"] = False
    if "intent" not in resp:
        resp["intent"] = "unknown"
    return resp

# ------------------------------------------------------------
# Helper function to calculate folder size recursively
# ------------------------------------------------------------
def get_folder_size(folder_path: Path) -> Dict[str, any]:
    total_size = 0
    file_count = 0
    folder_count = 0
    try:
        if not folder_path.exists():
            logger.warning(f"⚠️ Folder {folder_path} does not exist!")
            return {"size_bytes": 0, "size_mb": 0, "size_gb": 0, "files": 0, "folders": 0}
        for item in folder_path.rglob("*"):
            if item.is_file():
                try:
                    file_size = item.stat().st_size
                    total_size += file_size
                    file_count += 1
                except Exception as e:
                    logger.error(f"❌ Error reading file {item}: {e}")
            elif item.is_dir() and item != folder_path:
                folder_count += 1
    except Exception as e:
        logger.error(f"❌ Error calculating size for folder {folder_path}: {e}")
    return {
        "size_bytes": total_size,
        "size_mb": round(total_size / (1024**2), 2),
        "size_gb": round(total_size / (1024**3), 2),
        "files": file_count,
        "folders": folder_count
    }

# ------------------------------------------------------------
# 1. Add src path to sys.path and import modules (correct order)
# ------------------------------------------------------------
current_dir = Path(__file__).parent
src_path = current_dir / "src"
sys.path.insert(0, str(src_path))

from hybrid_rag import HybridRAG, QueryExpander
from core.preprocessor import DocumentPreprocessor
from fire_safety.fire_classifier import FireSafetyDocumentClassifier
from core.chunker import IndustrialChunker, ChunkingStrategy  

try:
    from src.pipeline import FireSafetyDocumentPipeline
    logger.info("✅ Real pipeline loaded successfully.")
    PIPELINE_AVAILABLE = True
except ImportError as e:
    logger.warning(f"⚠️ Error importing pipeline: {e}")
    class FireSafetyDocumentPipeline:
        def __init__(self, config=None, preprocessor=None, classifier=None, chunker=None, rag=None):
            pass
        def process_document(self, file_path, output_dir):
            logger.info(f"🔧 [Test] Processing file: {file_path}")
            return {
                "status": "success",
                "classification": {"document_type": "operational", "priority_level": "normal", "sections": []},
                "final_chunks": []
            }
    PIPELINE_AVAILABLE = True

# ------------------------------------------------------------
# 2. Folder configuration (exact paths)
# ------------------------------------------------------------
BASE_DIR = current_dir
UPLOAD_DIR = Path("C:/Users/Asia/Desktop/rag-system/data/raw")
PROCESSED_DIR = BASE_DIR / "processed"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
logger.info(f"📁 Upload (Raw) folder: {UPLOAD_DIR}")
logger.info(f"📁 Processed folder: {PROCESSED_DIR}")

# ------------------------------------------------------------
# 3. Status manager (from separated module)
# ------------------------------------------------------------
status_manager = SQLiteStatus()

# ------------------------------------------------------------
# 4. File service (from separated module)
# ------------------------------------------------------------
file_service = FileService(UPLOAD_DIR, PROCESSED_DIR)

# ------------------------------------------------------------
# 5. Create shared instances of dependencies (for pipeline injection)
# ------------------------------------------------------------
shared_preprocessor = DocumentPreprocessor()
shared_classifier = FireSafetyDocumentClassifier()
shared_chunker = IndustrialChunker(config={
    'strategy': ChunkingStrategy.TABLE_AWARE,
    'chunk_size_tokens': 800,
    'chunk_overlap_tokens': 20,
    'max_table_rows_per_chunk': 50,
    'preserve_tables': True
})

_rag_engine = None
def get_rag_engine():
    global _rag_engine
    if _rag_engine is None:
        try:
            _rag_engine = HybridRAG(
                collection_name="fire_department_docs",
                dense_model_path="./bge-m3-model",
                host="localhost",
                port=6333,
                recreate_collection=False,
                use_fp16=True
            )
            logger.info("✅ HybridRAG search engine ready.")
        except Exception as e:
            logger.error(f"❌ Error initializing search engine: {e}")
            _rag_engine = None
    return _rag_engine

# ------------------------------------------------------------
# 6. Thread pool for heavy tasks
# ------------------------------------------------------------
thread_pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)

_llm_engine = None
def get_llama_service():
    global _llm_engine
    if _llm_engine is None:
        try:
            model_path = os.getenv("LLAMA_MODEL_PATH", "./models/qwen2-7b-instruct-q5_k_m.gguf")
            _llm_engine = LocalLLMEngine(model_path=model_path, n_ctx=4096, n_gpu_layers=0)
        except Exception as e:
            logger.error(f"❌ Error loading LLM: {e}")
            _llm_engine = None
    return _llm_engine

# ------------------------------------------------------------
# 7. FastAPI application
# ------------------------------------------------------------
app = FastAPI(title="Firefighting Document Management System", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# ------------------------------------------------------------
# 8. Serve static files and templates
# ------------------------------------------------------------
static_dir = BASE_DIR / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates_dir = BASE_DIR / "templates"
templates_dir.mkdir(exist_ok=True)
templates = Jinja2Templates(directory=str(templates_dir))

# ------------------------------------------------------------
# 9. Home page
# ------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/chat", response_class=HTMLResponse)
async def chat_page(request: Request):
    return templates.TemplateResponse("chat.html", {"request": request})

@app.get("/favicon.ico")
async def favicon():
    return JSONResponse({})

# ------------------------------------------------------------
# 11. File upload (using FileService)
# ------------------------------------------------------------
@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        content = await file.read()
        result = file_service.save_uploaded_file(content, file.filename)
        if result is None:
            return JSONResponse({"success": False, "error": "This file has already been uploaded. Avoid re-uploading."}, status_code=409)
        status_manager.set(result["name"], "pending", "In queue", 0)
        asyncio.create_task(process_document_task(result["name"]))
        logger.info(f"📤 File uploaded: {result['name']}")
        return JSONResponse({"success": True, "filename": result["name"], "message": "Upload successful"})
    except Exception as e:
        logger.error(f"❌ Upload error: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

# ------------------------------------------------------------
# 12. Document processing task (executed in thread pool with dependency injection)
# ------------------------------------------------------------
async def process_document_task(filename: str):
    file_path = UPLOAD_DIR / filename
    if not file_path.exists():
        status_manager.set(filename, "failed", "File not found", 0)
        return
    process_id = f"{Path(filename).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = PROCESSED_DIR / process_id
    output_dir.mkdir(exist_ok=True)
    try:
        status_manager.set(filename, "processing", "Starting processing...", 10)
        loop = asyncio.get_running_loop()
        pipeline = FireSafetyDocumentPipeline(
            preprocessor=shared_preprocessor,
            classifier=shared_classifier,
            chunker=shared_chunker,
            rag=get_rag_engine()
        )
        status_manager.set(filename, "processing", "Preprocessing and classification...", 30)
        await asyncio.sleep(0.1)
        status_manager.set(filename, "processing", "Chunking...", 60)
        result = await loop.run_in_executor(
            thread_pool,
            pipeline.process_document,
            str(file_path),
            str(output_dir)
        )
        status_manager.set(filename, "processing", "Saving results...", 90)
        metadata_file = output_dir / f"metadata_{filename}.json"
        with open(metadata_file, "w", encoding='utf-8') as f:
            json.dump({
                "filename": filename,
                "process_id": process_id,
                "timestamp": datetime.now().isoformat(),
                "classification": result.get("classification", {}),
                "stats": result.get("chunking", {})
            }, f, ensure_ascii=False, indent=2)
        chunk_count = len(result.get("final_chunks", []))
        status_manager.set(filename, "completed", f"Processing completed. {chunk_count} chunks", 100)
        logger.info(f"✅ Processing completed: {filename} ({chunk_count} chunks)")
    except Exception as e:
        status_manager.set(filename, "failed", f"Error: {str(e)}", 0)
        logger.error(f"❌ Error processing {filename}: {e}")

# ------------------------------------------------------------
# 13. Processing status endpoints
# ------------------------------------------------------------
@app.get("/api/status/{filename}")
async def get_status(filename: str):
    status = status_manager.get(filename)
    if not status:
        return JSONResponse({"success": False, "error": "Not found"}, status_code=404)
    return JSONResponse({"success": True, **status})

@app.get("/api/status/all")
async def get_all_statuses():
    return JSONResponse({"success": True, "statuses": status_manager.all()})

# ------------------------------------------------------------
# 14. Start processing endpoints
# ------------------------------------------------------------
@app.post("/api/process/{filename}")
async def process_single_file(filename: str):
    file_path = UPLOAD_DIR / filename
    if not file_path.exists():
        return JSONResponse({"success": False, "error": "File not found"}, status_code=404)
    status_manager.set(filename, "pending", "In queue", 0)
    asyncio.create_task(process_document_task(filename))
    return JSONResponse({"success": True, "message": "Processing started"})

@app.post("/api/process/batch")
async def process_batch(request: Request):
    try:
        data = await request.json()
        filenames = data.get("filenames", [])
        if not filenames:
            return JSONResponse({"success": False, "error": "File list is empty"}, status_code=400)
        for filename in filenames:
            file_path = UPLOAD_DIR / filename
            if file_path.exists():
                status_manager.set(filename, "pending", "In queue", 0)
                asyncio.create_task(process_document_task(filename))
        return JSONResponse({"success": True, "message": f"{len(filenames)} files added to processing queue"})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

# ------------------------------------------------------------
# 15. Get processing results (اصلاح شده با glob)
# ------------------------------------------------------------
@app.get("/api/results/{filename}")
async def get_processing_results(filename: str):
    try:
        stem = Path(filename).stem
        process_folders = [f for f in PROCESSED_DIR.glob(f"{stem}_*") if f.is_dir()]
        if not process_folders:
            return JSONResponse({"success": False, "error": "No results found"}, status_code=404)
        latest_folder = max(process_folders, key=lambda p: p.stat().st_ctime)
        result_files = list(latest_folder.glob(f"results_*{stem}*.json"))
        if not result_files:
            return JSONResponse({"success": False, "error": "Result file not found"}, status_code=404)
        result_file = result_files[0]
        async with aiofiles.open(result_file, 'r', encoding='utf-8') as f:
            content = await f.read()
            data = json.loads(content)
        return JSONResponse({"success": True, "results": data})
    except Exception as e:
        logger.error(f"Error retrieving results for {filename}: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

# ------------------------------------------------------------
# 16. List files (using FileService and combining with status)
# ------------------------------------------------------------
@app.get("/api/files")
async def list_files():
    files = file_service.list_files()
    for f in files:
        status = status_manager.get(f["name"])
        f["status"] = status
    logger.info(f"📋 Listing files: {len(files)} files")
    return JSONResponse({"success": True, "files": files[:50], "total": len(files)})

# ------------------------------------------------------------
# 17. Delete file (including removal from Qdrant)
# ------------------------------------------------------------
@app.delete("/api/file/{filename}")
async def delete_file(filename: str):
    filename = unicodedata.normalize('NFC', filename)
    try:
        result = file_service.delete_file(filename)
        if result["deleted_count"] == 0:
            return JSONResponse({"success": False, "error": "File not found"}, status_code=404)
        status_manager.clear(filename)
        rag_engine = get_rag_engine()
        if rag_engine is not None:
            try:
                from qdrant_client.http import models
                filter_condition = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=filename))])
                rag_engine.client.delete(collection_name=rag_engine.collection_name, points_selector=models.FilterSelector(filter=filter_condition))
            except Exception as e:
                logger.error(f"⚠️ Error deleting from Qdrant for file {filename}: {e}")
        return JSONResponse({"success": True, "message": result["message"]})
    except Exception as e:
        logger.error(f"❌ Error deleting file {filename}: {e}", exc_info=True)
        return JSONResponse({"success": False, "error": f"Internal server error: {str(e)}"}, status_code=500)

# ------------------------------------------------------------
# 18. Simple search (currently empty)
# ------------------------------------------------------------
@app.get("/api/search")
async def search_documents(q: str = "", doc_type: str = "all", priority: str = "all", date: str = "all"):
    return JSONResponse({"success": True, "results": []})

# ==================================================
# Semantic search API with RAG
# ==================================================
@app.post("/api/rag/search")
async def rag_search(request: Request):
    rag_engine = get_rag_engine()
    if rag_engine is None:
        return JSONResponse({"success": False, "error": "Search engine not available"}, status_code=503)
    try:
        data = await request.json()
        query = data.get("query", "").strip()
        if not query:
            return JSONResponse({"success": False, "error": "Query cannot be empty"}, status_code=400)
        top_k = data.get("top_k", 5)
        use_reranker = data.get("use_reranker", True)
        filters = data.get("filters", {})
        results = rag_engine.hybrid_search(query=query, top_k_initial=50, top_k_final=top_k, use_reranker=use_reranker, filter_conditions=filters)
        return JSONResponse({"success": True, "query": query, "results": results, "count": len(results)})
    except Exception as e:
        logger.error(f"❌ Search error: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/api/rag/stats")
async def rag_stats():
    rag_engine = get_rag_engine()
    if rag_engine is None:
        return JSONResponse({"success": False, "error": "Search engine not available"}, status_code=503)
    try:
        stats = rag_engine.get_stats()
        return JSONResponse({"success": True, "stats": stats})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.post("/api/debug/search")
async def debug_search(request: Request):
    data = await request.json()
    query = data.get("query", "").strip()
    if not query:
        return JSONResponse({"success": False, "error": "Query cannot be empty"}, status_code=400)
    rag_engine = get_rag_engine()
    if rag_engine is None:
        return JSONResponse({"success": False, "error": "Search engine not available"}, status_code=503)
    try:
        results = rag_engine.hybrid_search(query, top_k_initial=10, top_k_final=10)
        debug_results = [{"score": r.get("score", 0.0), "text_preview": r.get("text", "")[:500] + "...", "metadata": r.get("metadata", {})} for r in results]
        return JSONResponse({"success": True, "results": debug_results, "count": len(debug_results)})
    except Exception as e:
        logger.error(f"❌ Debug search error: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

# ==================================================
# Chat API with role separation and smart gate
# ==================================================
@app.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    question = data.get("question", "").strip()
    role = data.get("role", "citizen")
    if not question:
        return JSONResponse({"success": False, "error": "Question cannot be empty"}, status_code=400)

    # ===== بخش جدید: چک مستقیم برای عبارات رایج (قبل از هر پردازش) =====
    # این کار باعث می‌شود حتی اگر intent_router هم آن‌ها را تشخیص ندهد، پاسخ داده شوند
    direct_greetings = [
        "سلام", "درود", "صبح بخیر", "ظهر بخیر", "عصر بخیر", "شب بخیر",
        "روز بخیر", "hi", "hello", "hey", "سلام علیکم", "علیکم سلام",
        "چطوری", "چطورید", "خوبی", "خوبید", "چه خبر"
    ]
    direct_general = [
        "یک سوال دارم", "می‌خواهم بپرسم", "سوالی دارم", "می‌تونم بپرسم",
        "یک پرسش دارم", "اجازه می‌دید بپرسم", "میتونم یک سوال بپرسم"
    ]
    
    # اگر سوال دقیقاً یا حدوداً یکی از عبارات احوالپرسی باشد
    if question.lower() in direct_greetings:
        response = get_greeting_response(role)
        return JSONResponse({"success": True, **standardize_response(response)})
    
    # اگر سوال یک عبارت عمومی برای شروع پرسش باشد
    if question.lower() in direct_general:
        response = {
            "answer": "بله، بفرمایید سوال خود را مطرح کنید. در حوزه‌ی ایمنی و آتش‌نشانی در خدمت شما هستم.",
            "citations": [],
            "confidence": 100,
            "escalate": False,
            "intent": "general_question"
        }
        return JSONResponse({"success": True, **standardize_response(response)})
    # ================================================================

    # ===== ادامه کد قبلی (تشخیص intent و فیلتر حوزه) =====
    intent = detect_intent(question)
    logger.info(f"🔍 intent detected: {intent} for question: {question}")
    is_table_request = any(word in question for word in ["جدول", "به صورت جدول", "table", "لیست"])
    logger.info(f"📊 Table request: {is_table_request}")

    if intent == "greeting":
        response = get_greeting_response(role)
        return JSONResponse({"success": True, **standardize_response(response)})
    if intent == "thanks":
        response = get_thanks_response(role)
        return JSONResponse({"success": True, **standardize_response(response)})
    if intent == "smalltalk":
        response = get_smalltalk_response(role)
        return JSONResponse({"success": True, **standardize_response(response)})
    if intent == "empty":
        return JSONResponse({"success": False, "error": "Question cannot be empty"}, status_code=400)

    # حالا که مشخص شد سوال تخصصی است، بررسی کن مرتبط با حوزه است یا نه
    from intent_router import is_fire_safety_related, get_out_of_domain_response
    if not is_fire_safety_related(question):
        response = get_out_of_domain_response()
        return JSONResponse({"success": True, **standardize_response(response)})

    # ادامه کد RAG (بقیه کد دقیقاً به همان شکل قبلی)
    rag_engine = get_rag_engine()
    if rag_engine is None:
        return JSONResponse({"success": False, "error": "Search engine not available"}, status_code=503)

    try:
        search_results = rag_engine.hybrid_search(question, top_k_initial=10, top_k_final=5)

        if not search_results:
            logger.info(f"⚠️ No results found in documents")
            response = {
                "answer": "در اسناد و اطلاعات موجود، پاسخی برای سوال شما یافت نشد. لطفاً سوال خود را دقیق‌تر مطرح کنید یا از کلیدواژه‌های دیگری استفاده کنید.",
                "citations": [],
                "confidence": 0,
                "escalate": False,
                "intent": "not_found"
            }
            return JSONResponse({"success": True, **standardize_response(response)})

        top_score = search_results[0].get("score", -100.0)
        logger.info(f"📊 Top raw score: {top_score:.4f}")

        THRESHOLD = 0.85

        if top_score < THRESHOLD:
            logger.info(f"🔻 Low score {top_score:.2f} < {THRESHOLD} → no relevant document found")
            response = {
                "answer": "با توجه به اسناد موجود، پاسخ دقیقی برای سوال شما یافت نشد. لطفاً سوال خود را با کلیدواژه‌های مرتبط‌تر تکرار کنید.",
                "citations": [],
                "confidence": 0,
                "escalate": False,
                "intent": "not_found"
            }
            return JSONResponse({"success": True, **standardize_response(response)})

        logger.info(f"🟢 High score {top_score:.2f} → specialized RAG")
        context_chunks = []
        for r in search_results:
            if r.get("score", -100) > 0:
                context_chunks.append({
                    "text": r["text"],
                    "source": r.get("metadata", {}).get("source", "Unknown"),
                    "page": r.get("metadata", {}).get("page", 1)
                })
        if not context_chunks:
            context_chunks = [{
                "text": search_results[0]["text"],
                "source": search_results[0].get("metadata", {}).get("source", "Unknown"),
                "page": search_results[0].get("metadata", {}).get("page", 1)
            }]
        logger.info(f"📄 متن اولین چانک (1000 کاراکتر اول): {context_chunks[0]['text'][:1000]}")
        llm_engine = get_llama_service()
        if llm_engine is None:
            return JSONResponse({"success": False, "error": "Chat service not available"}, status_code=503)

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            thread_pool, llm_engine.generate_response, question, context_chunks, role, is_table_request
        )

        confidence = int(round(100 / (1 + np.exp(-top_score)))) if top_score != 0 else 50
        result["confidence"] = confidence
        return JSONResponse({"success": True, **standardize_response(result)})

    except Exception as e:
        logger.error(f"❌ Error processing chat: {e}", exc_info=True)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

# ------------------------------------------------------------
# 19. Dashboard statistics – with recursive folder size calculation
# ------------------------------------------------------------
@app.get("/api/dashboard/stats")
async def get_dashboard_stats():
    try:
        upload_files = [f for f in UPLOAD_DIR.glob("*") if f.is_file() and not f.name.endswith('.meta.json')]
        total_files = len(upload_files)
        logger.info(f"📊 Total uploaded files: {total_files}")
        if total_files == 0:
            logger.info("📊 Dashboard stats: no files exist")
            return JSONResponse({"success": True, "stats": {
                "files": {"total": 0, "processed": 0, "failed": 0, "pending": 0, "processing": 0, "success_rate": 0},
                "documents": {"operational": 0, "reference": 0, "administrative": 0, "critical_priority": 0, "high_priority": 0, "medium_priority": 0, "low_priority": 0},
                "chunks": {"total": 0, "total_tokens": 0, "avg_tokens": 0, "with_warning": 0, "with_hazard": 0, "without_metadata": 0, "issues": 0},
                "tables": {"total": 0},
                "errors": {"preprocessor": 0, "classifier": 0, "chunker": 0, "enhancement": 0},
                "storage": {"raw": {"used_gb": 0, "used_mb": 0, "total_gb": 10, "percent": 0, "files": 0, "folders": 0}, "processed": {"used_gb": 0, "used_mb": 0, "total_gb": 5, "percent": 0, "files": 0, "folders": 0}},
                "alerts": {"high_priority_no_metadata": 0, "outdated_sops": 0, "new_docs_without_chunking": 0},
                "language": {"persian_ratio": 0, "english_ratio": 0, "mixed_ratio": 0, "dominant": "unknown"},
                "last_update": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }})
        all_files_data = []
        for f in upload_files:
            stat = f.stat()
            status = status_manager.get(f.name) or {}
            all_files_data.append({"name": f.name, "size": stat.st_size, "upload_time": stat.st_ctime, "status": status.get("status", "pending")})
        processed_files = sum(1 for f in all_files_data if f["status"] == "completed")
        failed_files = sum(1 for f in all_files_data if f["status"] == "failed")
        processing_files = sum(1 for f in all_files_data if f["status"] == "processing")
        pending_files = sum(1 for f in all_files_data if f["status"] == "pending")
        success_rate = round((processed_files / total_files * 100) if total_files else 0)
        existing_names = {f.name for f in upload_files}
        latest_results = {}
        for process_folder in PROCESSED_DIR.iterdir():
            if not process_folder.is_dir():
                continue
            folder_time = process_folder.stat().st_ctime
            for result_file in process_folder.glob("results_*.json"):
                try:
                    with open(result_file, 'r', encoding='utf-8') as f:
                        result = json.load(f)
                        original_filename = result.get("filename")
                        if original_filename not in existing_names:
                            continue
                        if (original_filename not in latest_results) or (folder_time > latest_results[original_filename]["time"]):
                            latest_results[original_filename] = {"time": folder_time, "result": result}
                except Exception as e:
                    logger.error(f"Error reading {result_file}: {e}")
        total_chunks = 0
        total_tokens = 0
        doc_type_count = {}
        priority_count = {"critical": 0, "important": 0, "normal": 0}
        tables_count = 0
        warnings_count = 0
        hazardous_count = 0
        chunks_without_metadata = 0
        critical_docs_with_missing_metadata = set()
        language_ratios = []
        for fname, data in latest_results.items():
            result = data["result"]
            chunks = result.get("final_chunks", [])
            total_chunks += len(chunks)
            doc_has_metadata_issue = False
            for chunk in chunks:
                metadata = chunk.get("metadata", {})
                total_tokens += metadata.get("token_count", 0)
                if metadata.get("has_warning"):
                    warnings_count += 1
                if metadata.get("has_hazard"):
                    hazardous_count += 1
                if not metadata.get("priority") or not metadata.get("document_type"):
                    chunks_without_metadata += 1
                    doc_has_metadata_issue = True
            classification = result.get("classification", {})
            doc_type = classification.get("document_type")
            if doc_type:
                doc_type_count[doc_type] = doc_type_count.get(doc_type, 0) + 1
            priority = classification.get("priority_level")
            if priority in priority_count:
                priority_count[priority] += 1
            if priority == "critical" and doc_has_metadata_issue:
                critical_docs_with_missing_metadata.add(fname)
            tables_count += result.get("preprocessing", {}).get("tables_count", 0)
            lang = result.get("preprocessing", {}).get("language_analysis", {})
            if lang:
                language_ratios.append({"persian": lang.get("persian_ratio", 0), "english": lang.get("english_ratio", 0), "mixed": lang.get("mixed_ratio", 0)})
        avg_persian = avg_english = avg_mixed = 0
        if language_ratios:
            count = len(language_ratios)
            avg_persian = sum(r["persian"] for r in language_ratios) / count
            avg_english = sum(r["english"] for r in language_ratios) / count
            avg_mixed = sum(r["mixed"] for r in language_ratios) / count
        if avg_persian > avg_english and avg_persian > avg_mixed:
            dominant = "persian"
        elif avg_english > avg_persian and avg_english > avg_mixed:
            dominant = "english"
        else:
            dominant = "mixed"
        high_priority_no_metadata = len(critical_docs_with_missing_metadata)
        outdated_sops = 0
        new_docs_without_chunking = pending_files
        error_counts = {"preprocessor": failed_files, "classifier": 0, "chunker": 0, "enhancement": 0}
        raw_stats = get_folder_size(UPLOAD_DIR)
        raw_storage_total = 10 * 1024**3
        raw_storage_used = raw_stats["size_bytes"]
        raw_storage_mb = raw_stats["size_mb"]
        raw_storage_gb = raw_stats["size_gb"]
        raw_file_count = raw_stats["files"]
        raw_folder_count = raw_stats["folders"]
        raw_storage_percent = round((raw_storage_used / raw_storage_total) * 100, 2) if raw_storage_total else 0
        processed_stats = get_folder_size(PROCESSED_DIR)
        processed_storage_total = 5 * 1024**3
        processed_storage_used = processed_stats["size_bytes"]
        processed_storage_mb = processed_stats["size_mb"]
        processed_storage_gb = processed_stats["size_gb"]
        processed_file_count = processed_stats["files"]
        processed_folder_count = processed_stats["folders"]
        processed_storage_percent = round((processed_storage_used / processed_storage_total) * 100, 2) if processed_storage_total else 0
        logger.info(f"📁 Raw folder: {raw_folder_count} subfolders, {raw_file_count} files, {raw_storage_mb} MB")
        logger.info(f"📁 Processed folder: {processed_folder_count} subfolders, {processed_file_count} files, {processed_storage_mb} MB")
        stats = {
            "files": {"total": total_files, "processed": processed_files, "failed": failed_files, "pending": pending_files, "processing": processing_files, "success_rate": success_rate},
            "documents": {**doc_type_count, "critical_priority": priority_count.get("critical", 0), "high_priority": priority_count.get("important", 0), "medium_priority": 0, "low_priority": priority_count.get("normal", 0)},
            "chunks": {"total": total_chunks, "total_tokens": total_tokens, "avg_tokens": round(total_tokens / total_chunks) if total_chunks else 0, "with_warning": warnings_count, "with_hazard": hazardous_count, "without_metadata": chunks_without_metadata, "issues": chunks_without_metadata},
            "tables": {"total": tables_count},
            "errors": error_counts,
            "storage": {"raw": {"used_gb": raw_storage_gb, "used_mb": raw_storage_mb, "total_gb": 10, "percent": raw_storage_percent, "files": raw_file_count, "folders": raw_folder_count}, "processed": {"used_gb": processed_storage_gb, "used_mb": processed_storage_mb, "total_gb": 5, "percent": processed_storage_percent, "files": processed_file_count, "folders": processed_folder_count}},
            "alerts": {"high_priority_no_metadata": high_priority_no_metadata, "outdated_sops": outdated_sops, "new_docs_without_chunking": new_docs_without_chunking},
            "language": {"persian_ratio": round(avg_persian, 2), "english_ratio": round(avg_english, 2), "mixed_ratio": round(avg_mixed, 2), "dominant": dominant},
            "last_update": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        logger.info(f"📊 Dashboard stats: {total_files} files, {total_chunks} chunks")
        return JSONResponse({"success": True, "stats": stats})
    except Exception as e:
        logger.error(f"❌ Error retrieving dashboard stats: {e}", exc_info=True)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

# ==================================================
# 20. Classification metadata (get and update) for manual correction
# ==================================================
@app.get("/api/classification/{filename}")
async def get_classification_metadata(filename: str):
    try:
        stem = Path(filename).stem
        process_folders = [f for f in PROCESSED_DIR.glob(f"{stem}_*") if f.is_dir()]
        if not process_folders:
            return JSONResponse({"success": False, "error": "No processed data found"}, status_code=404)
        latest_folder = max(process_folders, key=lambda p: p.stat().st_ctime)
        result_files = list(latest_folder.glob(f"results_*{stem}*.json"))
        if not result_files:
            return JSONResponse({"success": False, "error": "Result file not found"}, status_code=404)
        result_file = result_files[0]
        with open(result_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        classification = data.get("classification", {})
        metadata = {
            "domain": classification.get("document_type", ""),
            "subcategory": classification.get("subcategory", "general"),
            "audience_access": classification.get("audience_access", "expert"),
            "sensitivity": classification.get("sensitivity", "low"),
            "response_style": classification.get("response_style", "technical"),
            "priority": classification.get("priority_level", "normal"),
            "filename": filename,
            "process_folder": str(latest_folder)
        }
        return JSONResponse({"success": True, "metadata": metadata})
    except Exception as e:
        logger.error(f"Error getting classification for {filename}: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.post("/api/classification/update")
async def update_classification_metadata(request: Request):
    try:
        data = await request.json()
        filename = data.get("filename")
        process_folder = Path(data.get("process_folder"))
        if not filename or not process_folder.exists():
            return JSONResponse({"success": False, "error": "Invalid file or folder"}, status_code=400)
        stem = Path(filename).stem
        result_files = list(process_folder.glob(f"results_*{stem}*.json"))
        if not result_files:
            return JSONResponse({"success": False, "error": "Result file not found"}, status_code=404)
        result_file = result_files[0]
        with open(result_file, 'r', encoding='utf-8') as f:
            result_data = json.load(f)
        classification = result_data.get("classification", {})
        classification["document_type"] = data.get("domain", classification.get("document_type"))
        classification["subcategory"] = data.get("subcategory", classification.get("subcategory", "general"))
        classification["audience_access"] = data.get("audience_access", classification.get("audience_access", "expert"))
        classification["sensitivity"] = data.get("sensitivity", classification.get("sensitivity", "low"))
        classification["response_style"] = data.get("response_style", classification.get("response_style", "technical"))
        if "priority" in data:
            classification["priority_level"] = data["priority"]
        result_data["classification"] = classification
        for chunk in result_data.get("final_chunks", []):
            chunk_meta = chunk.get("metadata", {})
            chunk_meta["document_type"] = classification["document_type"]
            chunk_meta["subcategory"] = classification["subcategory"]
            chunk_meta["audience_access"] = classification["audience_access"]
            chunk_meta["sensitivity"] = classification["sensitivity"]
            chunk_meta["response_style"] = classification["response_style"]
            chunk["metadata"] = chunk_meta
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)
        rag_engine = get_rag_engine()
        if rag_engine is not None:
            try:
                from qdrant_client.http import models
                filter_condition = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=filename))])
                rag_engine.client.delete(collection_name=rag_engine.collection_name, points_selector=models.FilterSelector(filter=filter_condition))
                texts = [chunk.get("content", "") for chunk in result_data.get("final_chunks", [])]
                metadatas = []
                for chunk in result_data.get("final_chunks", []):
                    meta = chunk.get("metadata", {})
                    q_meta = {
                        "source": filename,
                        "chunk_id": chunk.get("chunk_id", ""),
                        "section": meta.get("section", ""),
                        "headers": meta.get("headers", []),
                        "has_table": meta.get("has_table", False),
                        "priority": meta.get("priority", "normal"),
                        "document_type": meta.get("document_type", ""),
                        "subcategory": meta.get("subcategory", "general"),
                        "audience_access": meta.get("audience_access", "expert"),
                        "sensitivity": meta.get("sensitivity", "low"),
                        "response_style": meta.get("response_style", "technical"),
                        "has_warning": meta.get("has_warning", False),
                        "has_emergency": meta.get("has_emergency", False),
                        "has_hazard": meta.get("has_hazard", False)
                    }
                    metadatas.append(q_meta)
                if texts and metadatas:
                    rag_engine.add_documents(texts, metadatas)
                logger.info(f"✅ Updated Qdrant for {filename} with {len(texts)} chunks")
            except Exception as e:
                logger.error(f"⚠️ Error updating Qdrant for {filename}: {e}")
        return JSONResponse({"success": True, "message": "Classification updated successfully"})
    except Exception as e:
        logger.error(f"Error updating classification: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/edit-classification", response_class=HTMLResponse)
async def edit_classification_page(request: Request):
    return templates.TemplateResponse("classification_editor.html", {"request": request})

# ------------------------------------------------------------
# 21. Run server
# ------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚒 Kashan Firefighting Document Management System - Final Version")
    print("="*60)
    print(f"📁 Upload (Raw) folder: {UPLOAD_DIR}")
    print(f"📁 Processed folder: {PROCESSED_DIR}")
    print("="*60 + "\n")
    uvicorn.run("dashboard:app", host="0.0.0.0", port=8000, reload=False, log_level="info")