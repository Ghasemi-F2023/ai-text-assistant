#!/usr/bin/env python3
"""
Cleaner script to remove all Python cache files (__pycache__ folders and .pyc/.pyo files).
"""

import os
import shutil
import sys


def clean_all_cache():
    """Completely clean all Python cache files in the current directory and subdirectories."""
    print("🧹 Cleaning Python cache...")

    current_dir = os.getcwd()
    cache_removed = 0

    # Walk through all directories
    for root, dirs, files in os.walk(current_dir):
        # Remove __pycache__ folders
        if "__pycache__" in dirs:
            pycache_path = os.path.join(root, "__pycache__")
            try:
                shutil.rmtree(pycache_path)
                print(f"✅ Removed: {os.path.relpath(pycache_path, current_dir)}")
                cache_removed += 1
            except Exception as e:
                print(f"⚠️ Error removing {pycache_path}: {e}")

        # Remove .pyc and .pyo files
        for file in files:
            if file.endswith((".pyc", ".pyo")):
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                    print(f"✅ Removed: {os.path.relpath(file_path, current_dir)}")
                    cache_removed += 1
                except Exception as e:
                    print(f"⚠️ Error removing {file_path}: {e}")

    print(f"\n🎯 {cache_removed} cache files/folders removed!")
    print("🔄 Please close and reopen your terminal/PowerShell for changes to take effect.")


if __name__ == "__main__":
    clean_all_cache()