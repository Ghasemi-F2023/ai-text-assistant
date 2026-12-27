"""
Main entry point for the Persian firefighting document RAG system.
"""

import sys
import os
import argparse
from pathlib import Path
import logging

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Add src to Python path
current_dir = Path(__file__).parent
src_path = current_dir / "src"
sys.path.insert(0, str(src_path))


def setup_logging(level=logging.INFO):
    """Configure logging to write to both console and logs/rag_system.log"""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/rag_system.log', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def check_dependencies(system_type="all"):
    """Check required dependencies based on system type."""
    if system_type == "rag":
        required_packages = [
            'fastapi',
            'uvicorn',
            'faiss',
            'sentence_transformers',
            'sqlite3'
        ]
    elif system_type == "fire_safety":
        required_packages = [
            'pypdf',
            'pdfplumber',
            'python-docx',
            'hazm',
            'PyYAML'
        ]
    else:  # all
        required_packages = [
            'fastapi',
            'uvicorn',
            'faiss',
            'sentence_transformers',
            'sqlite3',
            'pypdf',
            'pdfplumber',
            'python-docx',
            'hazm',
            'PyYAML'
        ]

    missing = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing.append(package)

    return missing


def setup_rag_server():
    """Start the RAG server."""
    logger = setup_logging()

    print("=" * 50)
    print("🚀 RAG system is starting...")
    print("=" * 50)

    # Check dependencies
    logger.info("🔍 Checking RAG dependencies...")
    missing = check_dependencies("rag")

    if missing:
        logger.error(f"❌ Missing dependencies: {missing}")
        logger.info("📦 Please run: pip install -r requirements.txt")
        return False

    logger.info("✅ All RAG dependencies are installed")

    # Check folders
    logger.info("📁 Checking project structure...")
    required_dirs = ['data', 'src', 'data/embeddings', 'output']

    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if not dir_path.exists():
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"  📂 Created folder: {dir_name}")

    # Import settings
    try:
        from src.config.settings import settings
        logger.info(f"✅ Settings loaded: {settings.BASE_DIR}")
    except ImportError as e:
        logger.warning(f"⚠️ Settings file not found: {e}")
        logger.info("📝 Creating default settings...")

        # Create default settings
        settings_dir = current_dir / "src" / "config"
        settings_dir.mkdir(parents=True, exist_ok=True)

        with open(settings_dir / 'settings.py', 'w', encoding='utf-8') as f:
            f.write("""
# Default settings for RAG system
class Settings:
    BASE_DIR = r"{}"
    DATA_DIR = BASE_DIR + "/data"
    EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
    CHUNK_SIZE = 600
    CHUNK_OVERLAP = 100

settings = Settings()
""".format(str(current_dir.absolute()).replace('\\', '\\\\')))

    # Start FastAPI
    logger.info("🌐 Starting FastAPI server...")
    print("\n🔗 Access URLs:")
    print("   📍 API Docs: http://localhost:8000/docs")
    print("   📍 Search: http://localhost:8000/api/search")
    print("   📍 Status: http://localhost:8000/api/health")
    print("\n🛑 Stop with: Ctrl+C")

    try:
        import uvicorn
        uvicorn.run(
            "src.api.endpoints:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
        return True
    except ImportError:
        logger.error("❌ uvicorn not found. Install it: pip install uvicorn[standard]")
        return False
    except Exception as e:
        logger.error(f"❌ Error starting server: {e}")
        return False


def setup_fire_safety_pipeline():
    """Setup the fire safety document processing pipeline."""
    logger = setup_logging()

    print("=" * 50)
    print("🚒 Persian Firefighting Document Processing System")
    print("=" * 50)

    # Check dependencies
    logger.info("🔍 Checking document processing dependencies...")
    missing = check_dependencies("fire_safety")

    if missing:
        logger.error(f"❌ Missing dependencies: {missing}")
        logger.info("📦 Please run: pip install pypdf pdfplumber python-docx hazm PyYAML")
        return False

    logger.info("✅ All document processing dependencies are installed")

    # Check folder structure
    logger.info("📁 Checking project structure...")
    required_dirs = ['input_documents', 'output', 'configs']

    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if not dir_path.exists():
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"  📂 Created folder: {dir_name}")

    # Create default config file if missing
    config_file = Path("configs/fire_safety.json")
    if not config_file.exists():
        logger.info("📝 Creating default configuration...")
        config_file.parent.mkdir(parents=True, exist_ok=True)

        default_config = {
            "preprocessor_config": {
                "document_type": "قانون",
                "normalization_level": "advanced",
                "extract_tables": True,
                "preserve_structure": True,
                "support_english_terms": True,
                "preserve_technical_terms": True
            },
            "classifier_config": {
                "operational_keywords": ["دستورالعمل", "روش اجرا", "مرحله", "اقدام فوری", "آتش", "حریق"],
                "reference_keywords": ["جدول", "مقادیر", "شماره", "کد", "استاندارد"],
                "administrative_keywords": ["بخشنامه", "دستور", "ابلاغ", "فرم", "گزارش"],
                "critical_keywords": ["اضطراری", "فوری", "خطر", "هشدار", "آتش", "انفجار", "سمی"]
            },
            "chunker_config": {
                "chunk_size_tokens": 400,
                "chunk_overlap_tokens": 80,
                "strategy": "hybrid",
                "preserve_tables": True,
                "max_table_rows_per_chunk": 10
            }
        }

        import json
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(default_config, f, ensure_ascii=False, indent=2)

        logger.info(f"✅ Configuration file created: {config_file}")

    return True


def process_fire_document(args):
    """Process a single firefighting document."""
    logger = setup_logging()

    try:
        # Load document processing modules
        from src.preprocessor import DocumentPreprocessor
        from src.fire_safety.fire_classifier import FireSafetyDocumentClassifier
        from src.chunker import IndustrialChunker, ChunkingStrategy

        logger.info(f"📄 Processing document: {args.file}")

        # Load configuration
        config = {}
        if args.config:
            import json
            with open(args.config, 'r', encoding='utf-8') as f:
                config = json.load(f)

        # 1. Preprocessing
        logger.info("Step 1: Preprocessing document...")
        preprocessor = DocumentPreprocessor(config.get('preprocessor_config', {}))
        preprocessed_doc = preprocessor.preprocess_file(args.file)

        # 2. Classification
        logger.info("Step 2: Classifying document...")
        classifier = FireSafetyDocumentClassifier(config.get('classifier_config', {}))
        doc_type = classifier.classify_document(preprocessed_doc.normalized_text)
        priority = classifier.detect_priority_level(preprocessed_doc.normalized_text)

        # 3. Chunking
        logger.info("Step 3: Chunking...")

        # Set strategy based on document type
        chunker_config = config.get('chunker_config', {}).copy()
        if doc_type == 'reference':
            chunker_config['strategy'] = ChunkingStrategy.TABLE_AWARE
        elif doc_type == 'operational':
            chunker_config['strategy'] = ChunkingStrategy.HYBRID

        chunker = IndustrialChunker(chunker_config)
        chunked_doc = chunker.chunk_document(
            document_id=preprocessed_doc.document_id,
            text=preprocessed_doc.normalized_text
        )

        # 4. Save results
        logger.info("Step 4: Saving results...")

        output_dir = Path(args.output or "output")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save preprocessed document
        preprocessed_file = output_dir / f"{preprocessed_doc.document_id}_preprocessed.json"
        preprocessed_doc.save_to_file(str(preprocessed_file), 'json')

        # Save chunked document
        chunked_file = output_dir / f"{preprocessed_doc.document_id}_chunked.json"
        chunked_doc.save_to_file(str(chunked_file))

        # Create report
        report_file = output_dir / f"{preprocessed_doc.document_id}_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(f"Firefighting Document Processing Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"📄 Input file: {args.file}\n")
            f.write(f"🆔 Document ID: {preprocessed_doc.document_id}\n")
            f.write(f"🏷️  Document type: {doc_type}\n")
            f.write(f"⚠️  Priority level: {priority}\n")
            f.write(f"📊 Tables found: {len(preprocessed_doc.tables)}\n")
            f.write(f"🧩 Number of chunks: {len(chunked_doc.chunks)}\n")
            f.write(f"🔤 English words: {preprocessed_doc.language_analysis.get('english_word_count', 0)}\n")
            f.write(f"📁 Output folder: {output_dir}\n\n")

            # Show sample chunks
            f.write("Sample chunks:\n")
            for i, chunk in enumerate(chunked_doc.chunks[:3]):
                f.write(f"\nChunk {i+1}:\n")
                f.write(f"  Type: {chunk.metadata.chunk_type.value}\n")
                f.write(f"  Tokens: {chunk.metadata.token_count}\n")
                f.write(f"  Text: {chunk.text[:100]}...\n")

        print(f"\n✅ Document processing completed!")
        print(f"📁 Results saved in {output_dir}:")
        print(f"   📄 Preprocessed: {preprocessed_file}")
        print(f"   ✂️  Chunked: {chunked_file}")
        print(f"   📋 Report: {report_file}")

        return True

    except Exception as e:
        logger.error(f"❌ Error processing document: {e}")
        return False


def batch_process_documents(args):
    """Batch process multiple documents."""
    logger = setup_logging()

    try:
        from glob import glob
        import json

        # Find files
        input_dir = Path(args.input_dir)
        patterns = args.pattern.split(',')
        file_paths = []

        for pattern in patterns:
            search_pattern = str(input_dir / pattern.strip())
            file_paths.extend(glob(search_pattern, recursive=True))

        if not file_paths:
            print(f"❌ No files matching {args.pattern} found in {input_dir}.")
            return False

        print(f"🔧 Batch processing {len(file_paths)} files")

        results = {
            'total_files': len(file_paths),
            'successful': 0,
            'failed': 0,
            'details': []
        }

        output_dir = Path(args.output or "batch_output")
        output_dir.mkdir(parents=True, exist_ok=True)

        for i, file_path in enumerate(file_paths, 1):
            print(f"\n[{i}/{len(file_paths)}] Processing: {Path(file_path).name}")

            try:
                # Use process_fire_document for each file
                class Args:
                    pass

                file_args = Args()
                file_args.file = file_path
                file_args.config = args.config
                file_args.output = str(output_dir / f"doc_{i}")

                # Create output folder for this document
                (output_dir / f"doc_{i}").mkdir(exist_ok=True)

                if process_fire_document(file_args):
                    results['successful'] += 1
                    results['details'].append({
                        'file': file_path,
                        'status': 'success'
                    })
                else:
                    results['failed'] += 1
                    results['details'].append({
                        'file': file_path,
                        'status': 'failed'
                    })

            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                results['failed'] += 1
                results['details'].append({
                    'file': file_path,
                    'status': 'error',
                    'error': str(e)
                })

        # Save batch results
        results_file = output_dir / "batch_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"\n✅ Batch processing completed!")
        print(f"📊 Total files: {results['total_files']}")
        print(f"✅ Successful: {results['successful']}")
        print(f"❌ Failed: {results['failed']}")
        print(f"📁 Output folder: {output_dir}")

        return True

    except Exception as e:
        logger.error(f"❌ Error in batch processing: {e}")
        return False


def test_system(args):
    """Test the document processing system."""
    logger = setup_logging(logging.INFO)

    print("🧪 Running Firefighting Document Processing System Test\n")

    # Test content
    test_content = """# Firefighting Document Processing System Test

## Section 1: Emergency Instructions

In case of fire:
1. Call 125
2. Use a fire extinguisher
3. Evacuate the area

### Safety Equipment Table:

| Equipment | Quantity | Location | Notes |
|-----------|----------|----------|-------|
| Fire extinguisher | 10 | Main corridors | Dry powder type |
| Gas mask | 25 | Safety room | ABEK filter |
| Safety shoes | 50 | Warehouse | Various sizes |

⚠️ Warning: Chemicals stored in the laboratory."""

    try:
        import tempfile
        import json

        # Create temporary test file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write(test_content)
            temp_file = f.name

        print("1. Testing Preprocessor...")
        try:
            from src.preprocessor import DocumentPreprocessor
            processor = DocumentPreprocessor()
            doc = processor.preprocess_file(temp_file, "test_doc")
            print(f"   ✅ Success - {len(doc.normalized_text)} characters")
            print(f"   ✅ Document ID: {doc.document_id}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
            return False

        print("\n2. Testing Classifier...")
        try:
            from src.fire_safety.fire_classifier import FireSafetyDocumentClassifier
            classifier = FireSafetyDocumentClassifier()
            doc_type = classifier.classify_document(test_content)
            priority = classifier.detect_priority_level(test_content)
            print(f"   ✅ Document type: {doc_type}")
            print(f"   ✅ Priority: {priority}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
            return False

        print("\n3. Testing Chunker...")
        try:
            from src.chunker import IndustrialChunker
            chunker = IndustrialChunker({'chunk_size_tokens': 300})
            chunks = chunker.chunk_document("test_doc", test_content)
            print(f"   ✅ Number of chunks: {len(chunks.chunks)}")

            # Show first chunk
            if chunks.chunks:
                first_chunk = chunks.chunks[0]
                print(f"   ✅ Sample chunk - Tokens: {first_chunk.metadata.token_count}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
            return False

        print("\n🎉 All tests passed successfully!")
        return True

    finally:
        # Clean up temporary file
        if 'temp_file' in locals() and os.path.exists(temp_file):
            os.unlink(temp_file)


def main():
    """Main entry function."""
    parser = argparse.ArgumentParser(
        description='Persian Firefighting Document RAG System',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='Main commands')

    # RAG server command
    rag_parser = subparsers.add_parser('rag', help='Start RAG server')
    rag_parser.add_argument('--verbose', '-v', action='store_true', help='Show details')

    # Fire document processing commands
    fire_parser = subparsers.add_parser('fire', help='Process firefighting documents')
    fire_subparsers = fire_parser.add_subparsers(dest='fire_command', help='Processing commands')

    # Single file processing
    process_parser = fire_subparsers.add_parser('process', help='Process a single document')
    process_parser.add_argument('file', help='Input file path')
    process_parser.add_argument('--output', '-o', help='Output folder')
    process_parser.add_argument('--config', '-c', help='JSON configuration file')

    # Batch processing
    batch_parser = fire_subparsers.add_parser('batch', help='Batch process documents')
    batch_parser.add_argument('input_dir', help='Input directory containing documents')
    batch_parser.add_argument('--output', '-o', help='Output folder')
    batch_parser.add_argument('--pattern', '-p', default='*.pdf,*.docx,*.txt',
                            help='File patterns (default: *.pdf,*.docx,*.txt)')
    batch_parser.add_argument('--config', '-c', help='JSON configuration file')

    # System test
    test_parser = fire_subparsers.add_parser('test', help='Run system tests')
    test_parser.add_argument('--verbose', '-v', action='store_true', help='Show details')

    # If no arguments provided, show help
    if len(sys.argv) == 1:
        parser.print_help()
        return

    args = parser.parse_args()

    if args.command == 'rag':
        setup_rag_server()
    elif args.command == 'fire':
        if args.fire_command == 'process':
            # Initial system check
            if not setup_fire_safety_pipeline():
                return
            # Process document
            process_fire_document(args)

        elif args.fire_command == 'batch':
            # Initial system check
            if not setup_fire_safety_pipeline():
                return
            # Batch processing
            batch_process_documents(args)

        elif args.fire_command == 'test':
            # Initial system check
            if not setup_fire_safety_pipeline():
                return
            # Run tests
            test_system(args)

        else:
            fire_parser.print_help()
    else:
        parser.print_help()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Operation stopped by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)