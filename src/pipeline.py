#!/usr/bin/env python3
# Pipeline.py - Main firefighting document processing pipeline
# Final version - February 2025
# Modifications: added language analysis, safe text extraction, improved reporting
# + added storage in Qdrant with HybridRAG
# + added 7-domain classification metadata (subcategory, audience_access, sensitivity, response_style)

import os
import sys
import json
import logging
from typing import Dict, Optional, Any, List
from datetime import datetime
from pathlib import Path

# Set core path
sys.path.insert(0, str(Path(__file__).parent / "core"))
from core.chunker import IndustrialChunker, DocumentChunk, ChunkMetadata, ChunkType

# Import project modules
from preprocessor import DocumentPreprocessor
from fire_safety.fire_classifier import FireSafetyDocumentClassifier
from hybrid_rag import HybridRAG, QueryExpander   # Added

logger = logging.getLogger(__name__)

class FireSafetyDocumentPipeline:
    """Integrated pipeline for processing firefighting documents."""
    
    def __init__(self,
                 config: Dict[str, Any] = None,
                 preprocessor=None,
                 classifier=None,
                 chunker=None,
                 rag=None):
        self.config = config or {}

        # Dependency injection (create new instances if not provided)
        if preprocessor is not None:
            self.preprocessor = preprocessor
        else:
            self.preprocessor = DocumentPreprocessor()

        if classifier is not None:
            self.classifier = classifier
        else:
            self.classifier = FireSafetyDocumentClassifier()

        if chunker is not None:
            self.chunker = chunker
        else:
            self.chunker = IndustrialChunker()

        # Access to language analyzer (must be after preprocessor initialization)
        self.processor = self.preprocessor.processor

        # Initialize Qdrant
        if rag is not None:
            self.rag = rag
        else:
            try:
                self.rag = HybridRAG(
                    collection_name="fire_department_docs",
                    dense_model_path="./bge-m3-model",
                    host="localhost",
                    port=6333,
                    recreate_collection=False,
                    use_fp16=True
                )
                logger.info("✅ HybridRAG ready for storage and search.")
            except Exception as e:
                logger.error(f"❌ Error initializing HybridRAG: {e}")
                self.rag = None

        logger.info("🚒 Firefighting pipeline initialized.")
    
    def _get_chunk_content(self, chunk) -> str:
        """Extract chunk text from any chunk structure."""
        possible_attrs = ['content', 'text', 'page_content', 'chunk_text', 'document']
        for attr in possible_attrs:
            if hasattr(chunk, attr):
                val = getattr(chunk, attr)
                if val:
                    return str(val)
        return str(chunk)
    
    def _get_chunk_id(self, chunk) -> str:
        """Extract chunk ID."""
        if hasattr(chunk, 'chunk_id'):
            return str(chunk.chunk_id)
        if hasattr(chunk, 'id'):
            return str(chunk.id)
        return f"chunk_{id(chunk)}"
    
    def _get_chunk_metadata(self, chunk):
        """Extract chunk metadata."""
        if hasattr(chunk, 'metadata') and chunk.metadata:
            return chunk.metadata
        return ChunkMetadata(
            chunk_id=self._get_chunk_id(chunk),
            type=ChunkType.TEXT,
            token_count=0
        )
    
    def _get_token_count(self, metadata) -> int:
        """Extract token count from metadata."""
        if hasattr(metadata, 'token_count'):
            return metadata.token_count
        if isinstance(metadata, dict):
            return metadata.get('token_count', 0)
        return 0
    
    def process_document(self, file_path: str, output_dir: str) -> Dict[str, Any]:
        """
        Complete document processing (5 steps + storage in Qdrant).
        """
        process_id = os.path.basename(output_dir)
        logger.info(f"📄 Starting processing: {file_path}")
        
        try:
            # ===== Step 1: Preprocessing =====
            logger.info("🔧 Step 1: Preprocessing")
            preprocessed = self.preprocessor.preprocess_file(file_path)
            
            # ===== Safe text extraction =====
            if hasattr(preprocessed, 'text'):
                document_text = preprocessed.text
            elif hasattr(preprocessed, 'normalized_text'):
                document_text = preprocessed.normalized_text
            elif hasattr(preprocessed, 'original_text'):
                document_text = preprocessed.original_text
            elif isinstance(preprocessed, dict):
                document_text = preprocessed.get('normalized_text') or preprocessed.get('text') or ''
            else:
                document_text = str(preprocessed)
            
            logger.info(f"   ✅ Text extracted: {len(document_text)} characters")
            
            # ===== Extract language analysis =====
            language_analysis = {}
            if hasattr(preprocessed, 'language_analysis'):
                language_analysis = preprocessed.language_analysis
            else:
                try:
                    language_analysis = self.processor.analyze_mixed_text(document_text)
                except:
                    language_analysis = {
                        'persian_ratio': 0,
                        'english_ratio': 0,
                        'mixed_ratio': 0,
                        'dominant_language': 'unknown'
                    }
            
            # ===== Step 2: Classification =====
            logger.info("🏷️ Step 2: Classification")
            doc_type = self.classifier.classify_document(document_text)
            priority = self.classifier.detect_priority_level(document_text)
            sections = self.classifier.extract_sections(document_text)
            
            # --- اضافه شده: متادیتاهای جدید (7 دامنه) ---
            subcategory = self.classifier.classify_subcategory(doc_type, document_text)
            audience_access = self.classifier.determine_audience_access(doc_type, document_text)
            doc_has_warning = self._contains_warning(document_text)
            doc_has_hazard = self._contains_chemical_hazards(document_text)
            sensitivity = self.classifier.determine_sensitivity(doc_type, priority, doc_has_warning, doc_has_hazard)
            response_style = self.classifier.determine_response_style(audience_access)
            # -----------------------------------------
            
            classification_result = {
                "document_type": doc_type,
                "priority_level": priority,
                "sections": sections,
                "subcategory": subcategory,           # جدید
                "audience_access": audience_access,   # جدید
                "sensitivity": sensitivity,           # جدید
                "response_style": response_style,     # جدید
                "timestamp": datetime.now().isoformat()
            }
            
            # ===== Step 3: Chunking =====
            logger.info("🧩 Step 3: Chunking")
            chunked_doc = self.chunker.chunk_document(
                document_id=process_id,
                text=document_text,
                metadata={"filename": os.path.basename(file_path), "type": doc_type}
            )
            
            # ===== Step 4: Enhance metadata with fire safety information =====
            logger.info("🔥 Step 4: Adding fire safety metadata")
            enhanced_chunks = self._enhance_chunks_with_fire_safety(
                chunked_doc.chunks, 
                classification_result
            )
            
            # ===== Step 5: Save results =====
            logger.info("💾 Step 5: Saving results")
            
            # Check for attributes in preprocessed
            tables_count = 0
            if hasattr(preprocessed, 'tables'):
                tables_count = len(preprocessed.tables)
            
            legal_structures = []
            if hasattr(preprocessed, 'legal_structure') and preprocessed.legal_structure:
                legal_structures = preprocessed.legal_structure.articles if hasattr(preprocessed.legal_structure, 'articles') else []
            elif hasattr(preprocessed, 'legal_structures'):
                legal_structures = preprocessed.legal_structures
            
            result = {
                "process_id": process_id,
                "filename": os.path.basename(file_path),
                "timestamp": datetime.now().isoformat(),
                "preprocessing": {
                    "text_length": len(document_text),
                    "tables_count": tables_count,
                    "legal_structures": legal_structures[:10] if legal_structures else [],
                    "language_analysis": language_analysis
                },
                "classification": classification_result,
                "chunking": {
                    "strategy": getattr(chunked_doc, 'strategy', 'hybrid'),
                    "total_chunks": len(enhanced_chunks),
                    "total_tokens": sum(
                        self._get_token_count(self._get_chunk_metadata(c))
                        for c in enhanced_chunks
                    )
                },
                "final_chunks": [
                    {
                        "chunk_id": self._get_chunk_id(c),
                        "content": self._get_chunk_content(c)[:500] + "..." 
                                   if len(self._get_chunk_content(c)) > 500 
                                   else self._get_chunk_content(c),
                        "metadata": {
                            "type": self._get_chunk_metadata(c).type.value 
                                    if hasattr(self._get_chunk_metadata(c), 'type') 
                                    and self._get_chunk_metadata(c).type 
                                    else "text",
                            "token_count": self._get_token_count(self._get_chunk_metadata(c)),
                            "priority": getattr(self._get_chunk_metadata(c), 'priority', priority),
                            "document_type": getattr(self._get_chunk_metadata(c), 'document_type', doc_type),
                            # اضافه شده: فیلدهای جدید
                            "subcategory": getattr(self._get_chunk_metadata(c), 'subcategory', 'general'),
                            "audience_access": getattr(self._get_chunk_metadata(c), 'audience_access', 'expert'),
                            "sensitivity": getattr(self._get_chunk_metadata(c), 'sensitivity', 'low'),
                            "response_style": getattr(self._get_chunk_metadata(c), 'response_style', 'technical'),
                            "has_warning": self._contains_warning(self._get_chunk_content(c)),
                            "has_emergency": self._contains_emergency_numbers(self._get_chunk_content(c)),
                            "has_hazard": self._contains_chemical_hazards(self._get_chunk_content(c))
                        }
                    }
                    for c in enhanced_chunks[:50]
                ]
            }
            
            # ===== Step 6: Store chunks in Qdrant =====
            if hasattr(self, 'rag') and self.rag is not None:
                logger.info("💾 Step 6: Storing chunks in Qdrant")
                texts = [self._get_chunk_content(c) for c in enhanced_chunks]
                metadatas = []
                for c in enhanced_chunks:
                    meta = {
                        "source": os.path.basename(file_path),
                        "chunk_id": self._get_chunk_id(c),
                        "section": getattr(self._get_chunk_metadata(c), 'section', ''),
                        "headers": getattr(self._get_chunk_metadata(c), 'headers', []),
                        "has_table": getattr(self._get_chunk_metadata(c), 'contains_table', False),
                        "priority": getattr(self._get_chunk_metadata(c), 'priority', priority),
                        "document_type": doc_type,
                        # اضافه شده: فیلدهای جدید برای Qdrant
                        "subcategory": getattr(self._get_chunk_metadata(c), 'subcategory', 'general'),
                        "audience_access": getattr(self._get_chunk_metadata(c), 'audience_access', 'expert'),
                        "sensitivity": getattr(self._get_chunk_metadata(c), 'sensitivity', 'low'),
                        "response_style": getattr(self._get_chunk_metadata(c), 'response_style', 'technical'),
                        "has_warning": self._contains_warning(self._get_chunk_content(c)),
                        "has_emergency": self._contains_emergency_numbers(self._get_chunk_content(c)),
                        "has_hazard": self._contains_chemical_hazards(self._get_chunk_content(c))
                    }
                    metadatas.append(meta)
                
                try:
                    self.rag.add_documents(texts, metadatas)
                    logger.info(f"✅ {len(texts)} chunks successfully stored in Qdrant.")
                except Exception as e:
                    logger.error(f"❌ Error storing in Qdrant: {e}")
            else:
                logger.warning("⚠️ Qdrant not available; chunks saved only to JSON.")

            # Save to JSON file
            result_file = Path(output_dir) / f"results_{os.path.basename(file_path)}.json"
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            
            logger.info(f"✅ Processing complete. {len(enhanced_chunks)} chunks created.")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error processing {file_path}: {e}", exc_info=True)
            raise
    
    def _enhance_chunks_with_fire_safety(self, chunks: List[DocumentChunk], 
                                          classification: Dict) -> List[DocumentChunk]:
        """Add firefighting-specific metadata to chunks."""
        for chunk in chunks:
            if not hasattr(chunk, 'metadata') or not chunk.metadata:
                chunk.metadata = ChunkMetadata(
                    chunk_id=self._get_chunk_id(chunk),
                    type=ChunkType.TEXT,
                    token_count=0
                )
            
            # متادیتای سطح سند (قدیمی)
            chunk.metadata.priority = classification.get("priority_level", "normal")
            chunk.metadata.document_type = classification.get("document_type", "operational")
            
            # متادیتاهای جدید
            chunk.metadata.subcategory = classification.get("subcategory", "general")
            chunk.metadata.audience_access = classification.get("audience_access", "expert")
            chunk.metadata.sensitivity = classification.get("sensitivity", "low")
            chunk.metadata.response_style = classification.get("response_style", "technical")
            
            chunk_text = self._get_chunk_content(chunk)
            
            if self._contains_warning(chunk_text):
                chunk.metadata.has_warning = True
                chunk.metadata.priority = "critical"
            else:
                chunk.metadata.has_warning = False
            
            if self._contains_emergency_numbers(chunk_text):
                chunk.metadata.has_emergency = True
            else:
                chunk.metadata.has_emergency = False
            
            if self._contains_chemical_hazards(chunk_text):
                chunk.metadata.has_hazard = True
            else:
                chunk.metadata.has_hazard = False
        
        return chunks
    
    def _contains_warning(self, text: str) -> bool:
        keywords = ["هشدار", "⚠️", "اخطار", "خطر", "آتش", "انفجار", "اضطراری"]
        return any(kw in text for kw in keywords)
    
    def _contains_emergency_numbers(self, text: str) -> bool:
        import re
        return bool(re.search(r'125|115|110|آتشنشانی', text))
    
    def _contains_chemical_hazards(self, text: str) -> bool:
        chemicals = ["استون", "بنزین", "گازوئیل", "اسید", "مواد شیمیایی", "سمی"]
        return any(ch in text for ch in chemicals)