# file_service.py
import os
import hashlib
import shutil
import sqlite3
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

# مسیر دیتابیس هش‌ها (همان files.db قبلی)
DB_PATH = Path(__file__).parent / "files.db"

class FileService:
    """مدیریت عملیات فایل‌ها و هش‌ها"""
    
    def __init__(self, upload_dir: Path, processed_dir: Path):
        self.upload_dir = upload_dir
        self.processed_dir = processed_dir
        self._init_db()
    
    def _init_db(self):
        """ایجاد جدول file_hashes اگر وجود نداشته باشد"""
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS file_hashes (
                    file_hash TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            conn.commit()
    
    def _get_file_hash(self, file_path: Path) -> str:
        """محاسبه SHA-256 هش فایل"""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()
    
    def _add_file_hash(self, file_hash: str, filename: str) -> bool:
        """
        افزودن هش فایل به دیتابیس.
        اگر هش تکراری باشد، False برمی‌گرداند.
        """
        try:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute('INSERT INTO file_hashes (file_hash, filename) VALUES (?, ?)',
                             (file_hash, filename))
                conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False
    
    def _remove_file_hash(self, file_hash: str):
        """حذف هش فایل از دیتابیس"""
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute('DELETE FROM file_hashes WHERE file_hash = ?', (file_hash,))
            conn.commit()
    
    def save_uploaded_file(self, file_content: bytes, original_filename: str) -> Optional[Dict[str, Any]]:
        """
        ذخیره فایل آپلود شده با بررسی تکراری بودن
        برمی‌گرداند: اطلاعات فایل ذخیره شده یا None اگر تکراری باشد
        """
        # ایجاد نام امن با timestamp
        stem = Path(original_filename).stem
        suffix = Path(original_filename).suffix
        safe_name = f"{stem}_{datetime.now().strftime('%Y%m%d%H%M%S')}{suffix}"
        file_path = self.upload_dir / safe_name
        
        # ذخیره موقت فایل
        with open(file_path, "wb") as f:
            f.write(file_content)
        
        # محاسبه هش و بررسی تکراری بودن
        file_hash = self._get_file_hash(file_path)
        if not self._add_file_hash(file_hash, safe_name):
            # هش تکراری است، فایل را حذف کن
            file_path.unlink()
            logger.warning(f"⚠️ فایل تکراری آپلود شد: {original_filename} (hash: {file_hash[:8]}...)")
            return None
        
        # دریافت اطلاعات فایل
        stat = file_path.stat()
        return {
            "name": safe_name,
            "original_name": original_filename,
            "size_bytes": stat.st_size,
            "size_mb": round(stat.st_size / (1024**2), 2),
            "upload_time": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "hash": file_hash
        }
    
    def delete_file(self, filename: str) -> Dict[str, Any]:
        """
        حذف فایل و داده‌های پردازش شده مرتبط
        برمی‌گرداند: {'success': bool, 'message': str, 'deleted_count': int}
        """
        file_path = self.upload_dir / filename
        deleted_count = 0
        messages = []
        
        # حذف فایل اصلی
        if file_path.exists():
            try:
                file_hash = self._get_file_hash(file_path)
                file_path.unlink()
                deleted_count += 1
                messages.append(f"فایل {filename} حذف شد")
                
                # حذف از دیتابیس هش
                self._remove_file_hash(file_hash)
            except Exception as e:
                return {"success": False, "message": f"خطا در حذف فایل: {e}", "deleted_count": 0}
        else:
            messages.append(f"فایل {filename} روی دیسک یافت نشد")
        
        # حذف پوشه‌های پردازش شده مرتبط
        stem = Path(filename).stem
        for folder in self.processed_dir.glob(f"{stem}_*"):
            if folder.is_dir():
                try:
                    shutil.rmtree(folder)
                    deleted_count += 1
                    messages.append(f"داده‌های پردازش شده {folder.name} حذف شد")
                except Exception as e:
                    messages.append(f"خطا در حذف پوشه {folder.name}: {e}")
        
        return {
            "success": True,
            "message": " | ".join(messages),
            "deleted_count": deleted_count
        }
    
    def list_files(self) -> List[Dict[str, Any]]:
        """لیست فایل‌های موجود در upload_dir"""
        files = []
        for f in self.upload_dir.glob("*"):
            if f.is_file() and not f.name.endswith('.meta.json'):
                stat = f.stat()
                files.append({
                    "name": f.name,
                    "size_mb": round(stat.st_size / (1024**2), 2),
                    "upload_time": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                    # وضعیت از status_manager دریافت می‌شود، اینجا نمی‌گذاریم
                })
        files.sort(key=lambda x: x["upload_time"], reverse=True)
        return files