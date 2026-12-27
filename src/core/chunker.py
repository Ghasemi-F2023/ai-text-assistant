"""
Industrial chunking for Persian-English documents with full table support.
Final version - Industrial Chunker v2.1
"""

import re
import json
import logging
import hashlib
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
import tiktoken
from datetime import datetime

# ==================== Configuration ====================

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/chunker.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== Custom JSON Encoder ====================

class ChunkerJSONEncoder(json.JSONEncoder):
    """Custom encoder for converting Enum and datetime to JSON."""
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, datetime):
            return obj.isoformat()
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        if hasattr(obj, 'to_dict'):
            return obj.to_dict()
        return super().default(obj)

# ==================== Data Structures ====================

class ChunkType(Enum):
    """Chunk types."""
    TEXT = "متن"
    TABLE = "جدول"
    ARTICLE = "ماده"
    PARAGRAPH = "بند"
    NOTE = "تبصره"
    CHAPTER = "فصل"
    SECTION = "بخش"
    HEADER = "سرصفحه"
    MIXED = "ترکیبی"

class ChunkingStrategy(Enum):
    """Chunking strategies."""
    SEMANTIC = "معنایی"
    TOKEN_WINDOW = "پنجره توکن"
    HYBRID = "ترکیبی"
    HIERARCHICAL = "سلسله‌مراتبی"
    TABLE_AWARE = "مبتنی بر جدول"

@dataclass
class TableMetadata:
    """Metadata specific to tables."""
    format: str = "markdown"
    rows: int = 0
    columns: int = 0
    has_header: bool = True
    table_index: int = 0
    part: Optional[int] = None
    total_parts: Optional[int] = None
    sample_data: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class ChunkMetadata:
    """Chunk metadata with table support."""
    chunk_id: str
    document_id: str
    chunk_type: ChunkType
    chunk_index: int
    token_count: int
    language: str = "fa"
    section: str = ""
    subsection: str = ""
    headers: List[str] = field(default_factory=list)
    has_technical_terms: bool = False
    english_word_count: int = 0
    semantic_score: float = 0.0
    position_in_doc: Tuple[int, int] = (0, 0)
    parent_chunk_id: Optional[str] = None
    child_chunks: List[str] = field(default_factory=list)
    processing_time: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # Table-specific information
    table_info: Optional[TableMetadata] = None
    contains_table: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with Enum conversion."""
        result = asdict(self)
        # Convert Enums to string values
        result['chunk_type'] = self.chunk_type.value
        # Convert tuple to list for JSON
        result['position_in_doc'] = list(self.position_in_doc)
        # Convert TableMetadata if present
        if self.table_info:
            result['table_info'] = self.table_info.to_dict()
        return result

@dataclass
class DocumentChunk:
    """Document chunk."""
    text: str
    metadata: ChunkMetadata
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'text': self.text,
            'metadata': self.metadata.to_dict(),
            'text_preview': self.text[:200] + "..." if len(self.text) > 200 else self.text
        }

@dataclass
class ChunkedDocument:
    """Chunked document."""
    document_id: str
    chunks: List[DocumentChunk]
    chunking_strategy: ChunkingStrategy
    chunking_config: Dict[str, Any]
    quality_metrics: Dict[str, Any]
    processing_metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with Enum conversion."""
        # Convert strategy to string value
        strategy_value = self.chunking_strategy.value if isinstance(self.chunking_strategy, Enum) else str(self.chunking_strategy)
        
        # Convert config
        config_serializable = {}
        for key, value in self.chunking_config.items():
            if isinstance(value, Enum):
                config_serializable[key] = value.value
            else:
                config_serializable[key] = value
        
        # Convert chunks
        chunks_serializable = []
        for chunk in self.chunks:
            if hasattr(chunk, 'to_dict'):
                chunks_serializable.append(chunk.to_dict())
            else:
                chunks_serializable.append({
                    'text': chunk.text,
                    'metadata': chunk.metadata.to_dict() if hasattr(chunk.metadata, 'to_dict') else asdict(chunk.metadata)
                })
        
        return {
            'document_id': self.document_id,
            'chunk_count': len(self.chunks),
            'chunking_strategy': strategy_value,
            'chunking_config': config_serializable,
            'quality_metrics': self.quality_metrics,
            'processing_metadata': self.processing_metadata,
            'chunks': chunks_serializable
        }
    
    def save_to_file(self, output_path: str):
        """Save chunked document using custom encoder."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2, cls=ChunkerJSONEncoder)
        
        logger.info(f"💾 Chunked document saved: {output_path}")

# ==================== Main IndustrialChunker Class ====================

class IndustrialChunker:
    """Industrial chunker for Persian-English RAG with table support."""
    
    # Industrial default configuration
    DEFAULT_CONFIG = {
        # Size settings
        'chunk_size_tokens': 600,
        'chunk_overlap_tokens': 100,
        'min_chunk_size': 100,
        'max_chunk_size': 1200,
        
        # Strategy
        'strategy': ChunkingStrategy.HYBRID,
        'preserve_headers': True,
        'preserve_technical_terms': True,
        'preserve_tables': True,  # New: preserve tables
        
        # Language
        'language_detection': True,
        'mixed_language_support': True,
        
        # Overlap
        'adaptive_overlap': True,
        'min_overlap_ratio': 0.1,
        'max_overlap_ratio': 0.2,
        
        # Tokenizer
        'tokenizer_model': 'gpt-3.5-turbo',
        'fallback_token_ratio': 1.3,
        
        # Structure
        'detect_sections': True,
        'detect_paragraphs': True,
        'detect_tables': True,  # New: detect tables
        
        # Table settings
        'max_table_rows_per_chunk': 15,  # Maximum table rows per chunk
        'table_header_repetition': True,  # Repeat table header in split chunks
        'table_chunk_type': 'mixed',  # 'table_only', 'text_only', 'mixed'
    }
    
    # Structural patterns (with table support)
    STRUCTURAL_PATTERNS = {
        'section': r'^(?:#+\s*|##\s*|###\s*|فصل\s+|بخش\s+|Chapter\s+|Section\s+)(.+)$',
        'subsection': r'^(?:####\s*|#####\s*|بند\s+|زیربخش\s+|Subsection\s+)(.+)$',
        'article': r'^ماده\s*(\d+)[\:\-\.]?\s*(.+)$',
        'note': r'^تبصره\s*(\d*)[\:\-\.]?\s*(.+)$',
        'paragraph': r'(?:\n\s*\n|\r\n\s*\r\n)',
        'sentence': r'(?<=[.!?؟])\s+(?=[آ-یA-Z])',
        
        # Table patterns
        'table_markdown': r'^\s*\|.*\|\s*$',  # Markdown table row
        'table_separator': r'^\s*\|[\s\-:\|]+\|\s*$',  # Table separator
        'table_start': r'^\s*(?:#+\s*)?(?:جدول|Table)\s*\d*[\.\)]?\s*[:\.]?\s*(.*)$',  # Table start
        'html_table': r'<\s*table[^>]*>.*?<\s*/\s*table\s*>',  # HTML table
    }
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize industrial chunker.
        
        Args:
            config: Chunking configuration.
        """
        # Merge default config with input config
        self.config = self.DEFAULT_CONFIG.copy()
        if config:
            # Convert strategy from string to Enum if needed
            if 'strategy' in config and isinstance(config['strategy'], str):
                strategy_map = {
                    'hybrid': ChunkingStrategy.HYBRID,
                    'semantic': ChunkingStrategy.SEMANTIC,
                    'token_window': ChunkingStrategy.TOKEN_WINDOW,
                    'hierarchical': ChunkingStrategy.HIERARCHICAL,
                    'table_aware': ChunkingStrategy.TABLE_AWARE,
                    'معنایی': ChunkingStrategy.SEMANTIC,
                    'پنجره توکن': ChunkingStrategy.TOKEN_WINDOW,
                    'ترکیبی': ChunkingStrategy.HYBRID,
                    'سلسله‌مراتبی': ChunkingStrategy.HIERARCHICAL,
                    'مبتنی بر جدول': ChunkingStrategy.TABLE_AWARE
                }
                if config['strategy'] in strategy_map:
                    config['strategy'] = strategy_map[config['strategy']]
            
            self.config.update(config)
        
        # Initialize tokenizer
        self.tokenizer = self._initialize_tokenizer()
        
        # Compile patterns
        self._compile_patterns()
        
        # Table counter
        self.table_counter = 0
        
        logger.info(f"🚀 IndustrialChunker (with table support) initialized")
        logger.info(f"   Strategy: {self.config['strategy'].value}")
        logger.info(f"   Chunk size: {self.config['chunk_size_tokens']} tokens")
        logger.info(f"   Max table rows per chunk: {self.config['max_table_rows_per_chunk']}")
    
    def _initialize_tokenizer(self):
        """Initialize tokenizer."""
        try:
            import tiktoken
            return tiktoken.encoding_for_model(self.config['tokenizer_model'])
        except ImportError:
            logger.warning("tiktoken not found, using simple tokenizer")
            return SimpleTokenizer(self.config['fallback_token_ratio'])
        except Exception as e:
            logger.warning(f"Error initializing tiktoken: {e}")
            return SimpleTokenizer(self.config['fallback_token_ratio'])
    
    def _compile_patterns(self):
        """Compile regex patterns."""
        self.compiled_patterns = {}
        for key, pattern in self.STRUCTURAL_PATTERNS.items():
            try:
                flags = re.MULTILINE | re.UNICODE
                if key in ['paragraph', 'sentence', 'html_table']:
                    flags |= re.DOTALL
                self.compiled_patterns[key] = re.compile(pattern, flags)
            except re.error as e:
                logger.error(f"Error compiling pattern {key}: {e}")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens accurately."""
        if hasattr(self.tokenizer, 'encode'):
            # tiktoken
            return len(self.tokenizer.encode(text))
        else:
            # simple tokenizer
            return self.tokenizer.count_tokens(text)
    
    def chunk_document(self, document_id: str, text: str, 
                      metadata: Dict[str, Any] = None) -> ChunkedDocument:
        """
        Industrial document chunking with table support.
        
        Args:
            document_id: Document ID.
            text: Normalized text.
            metadata: Additional metadata.
        
        Returns:
            ChunkedDocument: Chunked document.
        """
        logger.info(f"✂️ Starting chunking for document: {document_id}")
        
        # Language analysis
        language_info = self._analyze_language(text)
        
        # Extract semantic units (with tables)
        semantic_units = self._extract_semantic_units_with_tables(text)
        
        # Apply chunking strategy
        strategy = self.config.get('strategy', ChunkingStrategy.HYBRID)
        
        if strategy == ChunkingStrategy.TABLE_AWARE:
            chunks = self._table_aware_chunking(document_id, text, semantic_units, language_info)
        elif strategy == ChunkingStrategy.HYBRID:
            chunks = self._hybrid_chunking_with_tables(document_id, text, semantic_units, language_info)
        elif strategy == ChunkingStrategy.HIERARCHICAL:
            chunks = self._hierarchical_chunking(document_id, text, semantic_units, language_info)
        elif strategy == ChunkingStrategy.SEMANTIC:
            chunks = self._semantic_chunking(document_id, text, semantic_units, language_info)
        else:  # TOKEN_WINDOW
            chunks = self._token_window_chunking(document_id, text, language_info)
        
        # Quality evaluation
        quality_metrics = self._evaluate_chunking_quality(chunks)
        
        # Create chunked document
        chunked_doc = ChunkedDocument(
            document_id=document_id,
            chunks=chunks,
            chunking_strategy=strategy,
            chunking_config=self.config,
            quality_metrics=quality_metrics,
            processing_metadata={
                'processing_time': datetime.now().isoformat(),
                'original_text_length': len(text),
                'total_tokens': sum(c.metadata.token_count for c in chunks),
                'language_info': language_info,
                'table_count': len([c for c in chunks if c.metadata.contains_table]),
                'additional_metadata': metadata or {}
            }
        )
        
        logger.info(f"✅ Chunking complete: {len(chunks)} chunks generated")
        logger.info(f"   Number of tables detected: {chunked_doc.processing_metadata['table_count']}")
        
        return chunked_doc
    
    def chunk_preprocessed_document(self, preprocessed_doc: Dict[str, Any]) -> ChunkedDocument:
        """
        Chunk a preprocessed document.
        
        Args:
            preprocessed_doc: Preprocessed document (from preprocessor.py).
        
        Returns:
            ChunkedDocument: Chunked document.
        """
        logger.info(f"✂️ Chunking preprocessed document: {preprocessed_doc.get('document_id')}")
        
        # Extract information from preprocessed document
        document_id = preprocessed_doc.get('document_id', 'unknown')
        normalized_text = preprocessed_doc.get('normalized_text', '')
        
        # Additional metadata from preprocessing
        additional_metadata = {
            'file_path': preprocessed_doc.get('file_path'),
            'file_type': preprocessed_doc.get('file_type'),
            'tables_count': preprocessed_doc.get('tables_count', 0),
            'legal_structure': preprocessed_doc.get('legal_structure'),
            'language_analysis': preprocessed_doc.get('language_analysis', {}),
            'technical_terms': preprocessed_doc.get('technical_terms', {})
        }
        
        # Chunking
        return self.chunk_document(document_id, normalized_text, additional_metadata)
    
    # ==================== Table Processing Functions ====================
    
    def _extract_semantic_units_with_tables(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract semantic units from text with table support.
        
        Returns:
            List[Dict]: List of semantic units including tables.
        """
        units = []
        
        lines = text.split('\n')
        current_section = ""
        current_subsection = ""
        i = 0
        
        while i < len(lines):
            line = lines[i].strip()
            
            if not line:
                i += 1
                continue
            
            # 1. Check section header
            section_match = self.compiled_patterns['section'].match(line)
            if section_match:
                current_section = section_match.group(1).strip()
                current_subsection = ""
                units.append({
                    'type': 'section',
                    'text': line,
                    'title': current_section,
                    'line': i,
                    'level': 1
                })
                i += 1
                continue
            
            # 2. Check subsection header
            subsection_match = self.compiled_patterns['subsection'].match(line)
            if subsection_match:
                current_subsection = subsection_match.group(1).strip()
                units.append({
                    'type': 'subsection',
                    'text': line,
                    'title': current_subsection,
                    'line': i,
                    'level': 2,
                    'parent': current_section
                })
                i += 1
                continue
            
            # 3. Legal articles
            article_match = self.compiled_patterns['article'].match(line)
            if article_match:
                units.append({
                    'type': 'article',
                    'text': line,
                    'number': article_match.group(1),
                    'title': article_match.group(2).strip(),
                    'line': i,
                    'level': 3,
                    'section': current_section,
                    'subsection': current_subsection
                })
                i += 1
                continue

            # --- تشخیص عنوان جدول با Markdown (###) ---
            if line.startswith('###') and ('جدول' in line or 'Table' in line):
                table_data = self._extract_markdown_table(lines, i)
                if table_data:
                    self.table_counter += 1
                    table_analysis = self._analyze_table(table_data['table_text'])
                    units.append({
                        'type': 'table',
                        'text': table_data['table_text'],
                        'format': 'markdown',
                        'rows': table_analysis['rows'],
                        'columns': table_analysis['columns'],
                        'has_header': table_analysis['has_header'],
                        'table_index': self.table_counter,
                        'line': i,
                        'section': current_section,
                        'subsection': current_subsection,
                        'level': 4,
                        'table_title': table_data.get('title', f'جدول {self.table_counter}')
                    })
                    i = table_data['end_line'] + 1
                    continue
            # ---------------------------------------------
            
            # 4. Detect markdown table (original)
            if self._is_table_line(line):
                table_data = self._extract_markdown_table(lines, i)
                if table_data:
                    self.table_counter += 1
                    
                    # Analyze table
                    table_analysis = self._analyze_table(table_data['table_text'])
                    
                    units.append({
                        'type': 'table',
                        'text': table_data['table_text'],
                        'format': 'markdown',
                        'rows': table_analysis['rows'],
                        'columns': table_analysis['columns'],
                        'has_header': table_analysis['has_header'],
                        'table_index': self.table_counter,
                        'line': i,
                        'section': current_section,
                        'subsection': current_subsection,
                        'level': 4,
                        'table_title': table_data.get('title', f'جدول {self.table_counter}')
                    })
                    
                    i = table_data['end_line'] + 1
                    continue
            
            # 5. Detect HTML table
            html_table_match = self.compiled_patterns['html_table'].search('\n'.join(lines[i:i+100]))
            if html_table_match:
                table_text = html_table_match.group(0)
                table_analysis = self._analyze_html_table(table_text)
                
                self.table_counter += 1
                
                units.append({
                    'type': 'table',
                    'text': table_text,
                    'format': 'html',
                    'rows': table_analysis['rows'],
                    'columns': table_analysis['columns'],
                    'has_header': table_analysis['has_header'],
                    'table_index': self.table_counter,
                    'line': i,
                    'section': current_section,
                    'subsection': current_subsection,
                    'level': 4,
                    'table_title': f'جدول {self.table_counter}'
                })
                
                # Skip after HTML table
                i += table_text.count('\n') + 1
                continue
            
            # 6. Long paragraphs
            if len(line) > 30 and not line.startswith('#'):
                units.append({
                    'type': 'paragraph',
                    'text': line,
                    'section': current_section,
                    'subsection': current_subsection,
                    'line': i,
                    'level': 5
                })
            
            i += 1
        
        return units
        
    def _is_table_line(self, line: str) -> bool:
        """Check if a line is part of a markdown table (only lines with |)."""
        line = line.strip()
        if not line.startswith('|'):
            return False
        # Check table separator line
        if self.compiled_patterns['table_separator'].match(line):
            return True
        # Check table data row
        if self.compiled_patterns['table_markdown'].match(line):
            parts = [p.strip() for p in line.split('|') if p.strip()]
            if len(parts) >= 2:  # At least two columns
                return True
        return False
    
    def _extract_markdown_table(self, lines: List[str], start_idx: int) -> Optional[Dict[str, Any]]:
        """
        Extract a complete markdown table from lines, with extensive logging for debugging.
        """
        if start_idx >= len(lines):
            logger.info(f"   [TABLE_DEBUG] start_idx {start_idx} >= len(lines) {len(lines)} -> None")
            return None
        
        # Check preceding lines for table title (simple title without markdown)
        table_title = ""
        title_line = ""
        title_search_start = max(0, start_idx - 3)
        logger.info(f"   [TABLE_DEBUG] Searching for title in lines {title_search_start} to {start_idx-1}")
        for j in range(title_search_start, start_idx):
            line_stripped = lines[j].strip()
            title_match = self.compiled_patterns['table_start'].match(line_stripped)
            if title_match:
                table_title = title_match.group(1).strip()
                title_line = lines[j]
                logger.info(f"   [TABLE_DEBUG] Found title at line {j}: '{title_line}'")
                break
        
        # Collect table lines
        table_lines = []
        i = start_idx
        found_table_data = False
        max_lines_to_check = min(50, len(lines) - start_idx)
        logger.info(f"   [TABLE_DEBUG] Starting extraction from line {i}, checking up to {max_lines_to_check} lines")
        
        for offset in range(max_lines_to_check):
            current_line = lines[i + offset]
            current_line_stripped = current_line.strip()
            logger.info(f"   [TABLE_DEBUG] Line {i+offset}: raw='{repr(current_line)}', stripped='{current_line_stripped}'")
            
            if not current_line_stripped:
                logger.info(f"   [TABLE_DEBUG]   -> empty line, skipping")
                continue
            
            # Check for markdown table header (###)
            if current_line_stripped.startswith('###') and ('جدول' in current_line_stripped or 'Table' in current_line_stripped):
                logger.info(f"   [TABLE_DEBUG]   -> markdown table header detected")
                if found_table_data:
                    logger.info(f"   [TABLE_DEBUG]   -> but already in table, so this is next table, stopping")
                    break
                else:
                    table_lines.append(current_line)
                    found_table_data = True
                    logger.info(f"   [TABLE_DEBUG]   -> added as first line")
                    continue
            
            # Check for line starting with '|'
            if current_line_stripped.startswith('|'):
                logger.info(f"   [TABLE_DEBUG]   -> line starts with '|'")
                table_lines.append(current_line)
                found_table_data = True
                logger.info(f"   [TABLE_DEBUG]   -> added (current table lines count={len(table_lines)})")
                continue
            
            # Check for line starting with '---' (horizontal rule)
            if current_line_stripped.startswith('---'):
                logger.info(f"   [TABLE_DEBUG]   -> line starts with '---' (horizontal rule)")
                if found_table_data:
                    logger.info(f"   [TABLE_DEBUG]   -> horizontal rule after table data, stopping table")
                    break
                else:
                    logger.info(f"   [TABLE_DEBUG]   -> but no table data yet, ignoring")
                    continue
            
            # Any other line
            if found_table_data:
                logger.info(f"   [TABLE_DEBUG]   -> non-table line after data, stopping")
                break
            else:
                logger.info(f"   [TABLE_DEBUG]   -> non-table line and no data yet, skipping")
                continue
        
        logger.info(f"   [TABLE_DEBUG] Collected {len(table_lines)} lines")
        
        if len(table_lines) < 2:
            logger.info(f"   [TABLE_DEBUG] Table rejected: only {len(table_lines)} lines (<2)")
            return None
        
        table_text = '\n'.join(table_lines)
        logger.info(f"   [TABLE_DEBUG] Table text:\n{table_text}")
        
        # Add simple title if found and not already present
        if title_line and not any('###' in line for line in table_lines[:2]):
            table_text = title_line + "\n" + table_text
            logger.info(f"   [TABLE_DEBUG] Added simple title line: '{title_line}'")
        
        return {
            'table_text': table_text,
            'title': table_title,
            'start_line': i,
            'end_line': i + len(table_lines) - 1
        }
    def _analyze_table(self, table_text: str) -> Dict[str, Any]:
        """Analyze a markdown table."""
        lines = table_text.strip().split('\n')
        
        if len(lines) < 2:
            return {'rows': 0, 'columns': 0, 'has_header': False}
        
        # Count columns from first line
        first_line = lines[0].strip()
        columns = max(first_line.count('|') - 1, 0)
        
        # Check for header
        has_header = True
        if len(lines) >= 2:
            second_line = lines[1].strip()
            # If second line is a separator, the first line is the header
            has_header = bool(self.compiled_patterns['table_separator'].match(second_line))
        
        # Count data rows
        data_rows = 0
        for line in lines:
            line = line.strip()
            if line and line.startswith('|') and not self.compiled_patterns['table_separator'].match(line):
                data_rows += 1
        
        # Extract sample data
        sample_data = []
        for i in range(min(3, len(lines))):
            sample_data.append(lines[i][:100])  # First 100 characters
        
        return {
            'rows': data_rows,
            'columns': columns,
            'has_header': has_header,
            'sample_data': sample_data,
            'line_count': len(lines)
        }
    def _analyze_html_table(self, html_text: str) -> Dict[str, Any]:
        """Analyze an HTML table."""
        # Extract rows
        rows = len(re.findall(r'<tr[^>]*>', html_text, re.IGNORECASE))
        
        # Extract columns from first row
        columns = 0
        first_tr_match = re.search(r'<tr[^>]*>(.*?)</tr>', html_text, re.IGNORECASE | re.DOTALL)
        if first_tr_match:
            first_row = first_tr_match.group(1)
            columns = len(re.findall(r'<(?:td|th)[^>]*>', first_row, re.IGNORECASE))
        
        # Check for header (th)
        has_header = bool(re.search(r'<th[^>]*>', html_text, re.IGNORECASE))
        
        return {
            'rows': rows,
            'columns': columns,
            'has_header': has_header
        }
    
    def _split_large_table(self, table_unit: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split a large table into smaller tables.
        
        Args:
            table_unit: Large table unit.
            
        Returns:
            List[Dict]: List of split table units.
        """
        table_text = table_unit['text']
        format_type = table_unit.get('format', 'markdown')
        
        if format_type == 'markdown':
            return self._split_markdown_table(table_unit)
        else:  # HTML
            return [table_unit]  # Currently HTML tables are not split
    
    def _split_markdown_table(self, table_unit: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split a large markdown table."""
        table_text = table_unit['text']
        lines = table_text.strip().split('\n')
        
        if len(lines) <= self.config['max_table_rows_per_chunk'] + 2:  # +2 for header and separator
            return [table_unit]
        
        # Extract header and separator
        header_line = lines[0]
        separator_line = lines[1] if len(lines) > 1 and self.compiled_patterns['table_separator'].match(lines[1].strip()) else None
        
        # Data rows
        data_lines = []
        for line in lines:
            line = line.strip()
            if line and line.startswith('|') and not self.compiled_patterns['table_separator'].match(line):
                if line != header_line:  # Remove header from data
                    data_lines.append(line)
        
        # Split data
        max_rows_per_chunk = self.config['max_table_rows_per_chunk']
        table_parts = []
        
        for i in range(0, len(data_lines), max_rows_per_chunk):
            chunk_data_lines = data_lines[i:i + max_rows_per_chunk]
            
            # Build new table
            table_part_lines = [header_line]
            if separator_line:
                table_part_lines.append(separator_line)
            table_part_lines.extend(chunk_data_lines)
            
            table_part_text = '\n'.join(table_part_lines)
            
            # Create new table unit
            table_part = table_unit.copy()
            table_part['text'] = table_part_text
            table_part['rows'] = len(chunk_data_lines)
            table_part['part'] = len(table_parts) + 1
            table_part['total_parts'] = (len(data_lines) + max_rows_per_chunk - 1) // max_rows_per_chunk
            table_part['table_title'] = f"{table_unit.get('table_title', 'جدول')} (part {len(table_parts) + 1})"
            
            table_parts.append(table_part)
        
        return table_parts
    
    # ==================== Table-Aware Chunking Strategies ====================
    
    def _table_aware_chunking(self, doc_id: str, text: str,
                             semantic_units: List[Dict[str, Any]],
                             language_info: Dict[str, Any]) -> List[DocumentChunk]:
        """Table-aware strategy: prioritize table integrity."""
        logger.info("Using table-aware strategy")
        
        chunks = []
        chunk_index = 0
        
        # Group units with table priority
        groups = self._group_units_table_first(semantic_units)
        
        for group in groups:
            if group['type'] == 'table':
                # Split large tables
                if group.get('rows', 0) > self.config['max_table_rows_per_chunk']:
                    table_parts = self._split_large_table(group)
                    
                    for part in table_parts:
                        chunk = self._create_table_chunk(
                            doc_id, part, chunk_index, language_info
                        )
                        chunks.append(chunk)
                        chunk_index += 1
                else:
                    # Small table
                    chunk = self._create_table_chunk(
                        doc_id, group, chunk_index, language_info
                    )
                    chunks.append(chunk)
                    chunk_index += 1
            else:
                # Other content
                chunk_text = group['text']
                chunk_tokens = self.count_tokens(chunk_text)
                
                if chunk_tokens > self.config['chunk_size_tokens']:
                    # Split large content
                    sub_chunks = self._split_text_with_token_window(
                        doc_id, chunk_text, chunk_index, group, language_info
                    )
                    chunks.extend(sub_chunks)
                    chunk_index += len(sub_chunks)
                else:
                    chunk = self._create_chunk(
                        doc_id, chunk_text, chunk_index,
                        group['units'], language_info,
                        ChunkType.TEXT
                    )
                    chunks.append(chunk)
                    chunk_index += 1
        
        # Apply overlap
        if self.config['chunk_overlap_tokens'] > 0:
            chunks = self._apply_overlap_with_table_awareness(chunks)
        
        return chunks
    
    def _hybrid_chunking_with_tables(self, doc_id: str, text: str,
                                    semantic_units: List[Dict[str, Any]],
                                    language_info: Dict[str, Any]) -> List[DocumentChunk]:
        """Hybrid strategy with table support."""
        logger.info("Using hybrid strategy with table support")
        
        chunks = []
        
        # Group semantic units considering tables
        groups = self._group_semantic_units_with_tables(semantic_units)
        
        current_chunk_text = ""
        current_chunk_units = []
        chunk_index = 0
        
        for group in groups:
            group_text = group['text']
            group_tokens = self.count_tokens(group_text)
            
            # If group is a table
            if group['type'] == 'table':
                # Save current chunk if exists
                if current_chunk_text:
                    chunk = self._create_chunk(
                        doc_id, current_chunk_text, chunk_index,
                        current_chunk_units, language_info,
                        ChunkType.MIXED
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_chunk_text = ""
                    current_chunk_units = []
                
                # Process table
                if group.get('rows', 0) > self.config['max_table_rows_per_chunk']:
                    # Split large table
                    table_parts = self._split_large_table(group)
                    for part in table_parts:
                        chunk = self._create_table_chunk(
                            doc_id, part, chunk_index, language_info
                        )
                        chunks.append(chunk)
                        chunk_index += 1
                else:
                    # Small table
                    chunk = self._create_table_chunk(
                        doc_id, group, chunk_index, language_info
                    )
                    chunks.append(chunk)
                    chunk_index += 1
            
            # If group is large text
            elif group_tokens > self.config['chunk_size_tokens']:
                # Save current chunk
                if current_chunk_text:
                    chunk = self._create_chunk(
                        doc_id, current_chunk_text, chunk_index,
                        current_chunk_units, language_info,
                        ChunkType.TEXT
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_chunk_text = ""
                    current_chunk_units = []
                
                # Split large group
                sub_chunks = self._split_text_with_token_window(
                    doc_id, group_text, chunk_index, group, language_info
                )
                chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)
            
            # If adding the group exceeds the limit
            elif self.count_tokens(current_chunk_text + "\n\n" + group_text) > self.config['chunk_size_tokens']:
                # Save current chunk
                if current_chunk_text:
                    chunk = self._create_chunk(
                        doc_id, current_chunk_text, chunk_index,
                        current_chunk_units, language_info,
                        ChunkType.TEXT
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                # Start new chunk
                current_chunk_text = group_text
                current_chunk_units = group['units']
            
            else:
                # Add to current chunk
                if current_chunk_text:
                    current_chunk_text += "\n\n" + group_text
                    current_chunk_units.extend(group['units'])
                else:
                    current_chunk_text = group_text
                    current_chunk_units = group['units']
        
        # Save last chunk
        if current_chunk_text:
            chunk_type = ChunkType.MIXED if any(u['type'] == 'table' for u in current_chunk_units) else ChunkType.TEXT
            chunk = self._create_chunk(
                doc_id, current_chunk_text, chunk_index,
                current_chunk_units, language_info,
                chunk_type
            )
            chunks.append(chunk)
        
        # Apply overlap
        if self.config['chunk_overlap_tokens'] > 0:
            chunks = self._apply_overlap_with_table_awareness(chunks)
        
        return chunks
    
    def _group_units_table_first(self, units: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Group units with table priority - each table becomes its own group."""
        groups = []
        current_text_group = None
        
        for unit in units:
            if unit['type'] == 'table':
                # اگر گروه متنی در حال ساخت داریم، ابتدا آن را ذخیره کن
                if current_text_group:
                    groups.append(current_text_group)
                    current_text_group = None
                
                # هر جدول به عنوان یک گروه مستقل اضافه می‌شود
                groups.append({
                    'type': 'table',
                    'text': unit['text'],
                    'units': [unit],
                    'rows': unit.get('rows', 0),
                    'columns': unit.get('columns', 0),
                    'format': unit.get('format', 'markdown'),
                    'table_title': unit.get('table_title', '')
                })
            else:
                # متن غیرجدول
                if current_text_group:
                    current_text_group['text'] += "\n\n" + unit['text']
                    current_text_group['units'].append(unit)
                else:
                    current_text_group = {
                        'type': 'text',
                        'text': unit['text'],
                        'units': [unit]
                    }
        
        # ذخیره آخرین گروه متنی
        if current_text_group:
            groups.append(current_text_group)
        
        return groups    
    def _group_units_table_first(self, units: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Group units with table priority - each table becomes its own group."""
        groups = []
        current_text_group = None
        
        for unit in units:
            if unit['type'] == 'table':
                # اگر گروه متنی در حال ساخت داریم، ابتدا آن را ذخیره کن
                if current_text_group:
                    groups.append(current_text_group)
                    current_text_group = None
                
                # هر جدول به عنوان یک گروه مستقل اضافه می‌شود
                groups.append({
                    'type': 'table',
                    'text': unit['text'],
                    'units': [unit],
                    'rows': unit.get('rows', 0),
                    'columns': unit.get('columns', 0),
                    'format': unit.get('format', 'markdown'),
                    'table_title': unit.get('table_title', '')
                })
            else:
                # متن غیرجدول
                if current_text_group:
                    current_text_group['text'] += "\n\n" + unit['text']
                    current_text_group['units'].append(unit)
                else:
                    current_text_group = {
                        'type': 'text',
                        'text': unit['text'],
                        'units': [unit]
                    }
        
        # ذخیره آخرین گروه متنی
        if current_text_group:
            groups.append(current_text_group)
        
        return groups
    
    def _create_table_chunk(self, doc_id: str, table_group: Dict[str, Any], 
                           index: int, language_info: Dict[str, Any]) -> DocumentChunk:
        """Create a chunk for a table."""
        # Table information
        table_info = TableMetadata(
            format=table_group.get('format', 'markdown'),
            rows=table_group.get('rows', 0),
            columns=table_group.get('columns', 0),
            has_header=True,
            table_index=table_group.get('table_index', 0),
            part=table_group.get('part'),
            total_parts=table_group.get('total_parts'),
            sample_data=table_group.get('sample_data', [])
        )
        
        # Identify headers
        headers = []
        section = ""
        subsection = ""
        
        for unit in table_group['units']:
            if unit.get('section'):
                section = unit['section']
                headers.append(unit['section'])
            if unit.get('subsection'):
                subsection = unit['subsection']
                headers.append(unit['subsection'])
        
        # Add table title
        table_title = table_group.get('table_title', f"جدول {table_group.get('table_index', '')}")
        headers.append(table_title)
        
        # Determine chunk type
        chunk_type = ChunkType.TABLE
        
        # Content analysis
        has_technical_terms = self._has_technical_terms(table_group['text'])
        english_word_count = len(re.findall(r'\b[A-Za-z][A-Za-z0-9._@/#&-]*\b', table_group['text']))
        
        # Create metadata
        chunk_metadata = ChunkMetadata(
            chunk_id=f"{doc_id}_table_{index:04d}",
            document_id=doc_id,
            chunk_type=chunk_type,
            chunk_index=index,
            token_count=self.count_tokens(table_group['text']),
            language='fa-en' if language_info.get('is_mixed', False) else 'fa',
            section=section,
            subsection=subsection,
            headers=headers,
            has_technical_terms=has_technical_terms,
            english_word_count=english_word_count,
            semantic_score=0.9,  # High score for tables
            contains_table=True,
            table_info=table_info
        )
        
        return DocumentChunk(
            text=table_group['text'],
            metadata=chunk_metadata
        )
    
    def _split_text_with_token_window(self, doc_id: str, text: str, start_index: int,
                                     group: Dict[str, Any], language_info: Dict[str, Any]) -> List[DocumentChunk]:
        """Split large text using a token window."""
        chunks = []
        
        chunk_size = self.config['chunk_size_tokens']
        overlap = self.config['chunk_overlap_tokens']
        
        sentences = self._split_into_sentences(text)
        
        current_chunk = []
        current_tokens = 0
        chunk_index = start_index
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            if current_tokens + sentence_tokens > chunk_size and current_chunk:
                # Save current chunk
                chunk_text = "\n".join(current_chunk)
                chunk = self._create_chunk(
                    doc_id, chunk_text.strip(), chunk_index,
                    group['units'], language_info, ChunkType.TEXT
                )
                chunks.append(chunk)
                chunk_index += 1
                
                # Start new chunk with overlap
                if overlap > 0:
                    overlap_sentences = self._get_overlap_sentences(current_chunk, overlap)
                    current_chunk = overlap_sentences + [sentence]
                    current_tokens = sum(self.count_tokens(s) for s in current_chunk)
                else:
                    current_chunk = [sentence]
                    current_tokens = sentence_tokens
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens
        
        # Save last chunk
        if current_chunk:
            chunk_text = "\n".join(current_chunk)
            chunk = self._create_chunk(
                doc_id, chunk_text.strip(), chunk_index,
                group['units'], language_info, ChunkType.TEXT
            )
            chunks.append(chunk)
        
        return chunks
    
    def _apply_overlap_with_table_awareness(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Apply overlap with table awareness."""
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = []
        
        for i, chunk in enumerate(chunks):
            if i > 0 and not chunks[i-1].metadata.contains_table:
                # Apply overlap only for non-table chunks
                prev_chunk = chunks[i-1]
                overlap_tokens = min(
                    self.config['chunk_overlap_tokens'],
                    int(prev_chunk.metadata.token_count * 0.2)
                )
                
                if overlap_tokens > 20:  # At least 20 tokens
                    overlap_text = self._get_overlap_text(prev_chunk.text, overlap_tokens)
                    
                    if overlap_text:
                        new_text = overlap_text + "\n\n" + chunk.text
                        
                        # Create new chunk with overlap
                        new_metadata = ChunkMetadata(
                            chunk_id=chunk.metadata.chunk_id + "_ov",
                            document_id=chunk.metadata.document_id,
                            chunk_type=chunk.metadata.chunk_type,
                            chunk_index=chunk.metadata.chunk_index,
                            token_count=self.count_tokens(new_text),
                            language=chunk.metadata.language,
                            section=chunk.metadata.section,
                            subsection=chunk.metadata.subsection,
                            headers=chunk.metadata.headers + ["(overlap)"],
                            has_technical_terms=chunk.metadata.has_technical_terms,
                            english_word_count=chunk.metadata.english_word_count,
                            semantic_score=chunk.metadata.semantic_score,
                            contains_table=chunk.metadata.contains_table,
                            table_info=chunk.metadata.table_info
                        )
                        
                        overlapped_chunks.append(DocumentChunk(
                            text=new_text,
                            metadata=new_metadata
                        ))
                        continue
            
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks
    
    # ==================== Common Functions ====================
    
    def _analyze_language(self, text: str) -> Dict[str, Any]:
        """Analyze text language."""
        if not text:
            return {
                'persian_ratio': 0,
                'english_ratio': 0,
                'english_word_count': 0,
                'is_mixed': False,
                'dominant_language': 'unknown'
            }
        
        # Simple analysis
        persian_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        english_chars = sum(1 for c in text if 'A' <= c <= 'z')
        total_chars = len(text)
        
        english_words = len(re.findall(r'\b[A-Za-z][A-Za-z0-9._@/#&-]*\b', text))
        
        persian_ratio = persian_chars / total_chars if total_chars > 0 else 0
        english_ratio = english_chars / total_chars if total_chars > 0 else 0
        
        return {
            'persian_ratio': persian_ratio,
            'english_ratio': english_ratio,
            'english_word_count': english_words,
            'is_mixed': persian_chars > 0 and english_chars > 0,
            'dominant_language': 'persian' if persian_ratio > english_ratio else 'english'
        }
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences considering paragraphs (double newlines)."""
        sentences = []
        
        # First split by paragraphs (double newlines)
        paragraphs = re.split(r'\n\s*\n', text)
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # Within each paragraph, split by sentence endings
            # Sentence pattern protecting technical terms
            sentence_endings = r'(?<!\b\w\.\w)(?<!\b\w\.\w\.)(?<!\b\w\.)(?<=[.!?؟])\s+(?=[آ-یA-Z])'
            para_sentences = re.split(sentence_endings, para)
            sentences.extend([s.strip() for s in para_sentences if s.strip()])
        
        # If no sentences found (text without punctuation), return the whole paragraph as a sentence
        if not sentences:
            sentences = [text.strip()]
        
        return sentences
    
    def _get_overlap_sentences(self, sentences: List[str], overlap_tokens: int) -> List[str]:
        """Extract overlapping sentences."""
        overlap_text = ""
        overlap_token_count = 0
        
        # From end to start
        for sentence in reversed(sentences):
            sentence_tokens = self.count_tokens(sentence)
            if overlap_token_count + sentence_tokens > overlap_tokens:
                break
            
            overlap_text = sentence + "\n" + overlap_text if overlap_text else sentence
            overlap_token_count += sentence_tokens
        
        return [s for s in overlap_text.split('\n') if s]
    
    def _get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        """Extract overlapping text from the end of a chunk."""
        sentences = self._split_into_sentences(text)
        
        overlap_text = ""
        overlap_token_count = 0
        
        # From end to start
        for sentence in reversed(sentences):
            sentence_tokens = self.count_tokens(sentence)
            if overlap_token_count + sentence_tokens > overlap_tokens:
                break
            
            overlap_text = sentence + "\n" + overlap_text if overlap_text else sentence
            overlap_token_count += sentence_tokens
        
        return overlap_text.strip()
    
    def _has_technical_terms(self, text: str) -> bool:
        """Check for technical terms."""
        tech_patterns = [
            r'\b(?:API|HTTP|JSON|XML|SQL|NoSQL|REST|SOAP)\b',
            r'\b\d+\.\d+(?:\.\d+)*\b',
            r'https?://',
            r'@\w+\.\w+',
            r'\b[A-Z]{2,}\b',
        ]
        
        for pattern in tech_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def _calculate_semantic_score(self, text: str, units: List[Dict[str, Any]]) -> float:
        """Calculate semantic score."""
        score = 0.0
        
        # Score for having headers
        has_header = any(u['type'] in ['section', 'subsection', 'article'] for u in units)
        if has_header:
            score += 0.3
        
        # Score for having a table
        has_table = any(u['type'] == 'table' for u in units)
        if has_table:
            score += 0.4
        
        # Score for appropriate length
        token_count = self.count_tokens(text)
        min_size = self.config.get('min_chunk_size', 100)
        max_size = self.config.get('max_chunk_size', 1200)
        
        if min_size <= token_count <= self.config['chunk_size_tokens']:
            score += 0.3
        elif token_count > max_size:
            score -= 0.2
        
        # Score for coherent structure
        sentences = self._split_into_sentences(text)
        if 2 <= len(sentences) <= 10:
            score += 0.2
        
        return min(max(score, 0), 1)
    
    def _create_chunk(self, doc_id: str, text: str, index: int,
                     units: List[Dict[str, Any]], language_info: Dict[str, Any],
                     chunk_type: ChunkType) -> DocumentChunk:
        """Create a generic chunk."""
        # Check if unit contains a table
        has_table = any(unit['type'] == 'table' for unit in units)
        
        if has_table and chunk_type != ChunkType.TABLE:
            chunk_type = ChunkType.MIXED
        
        # Identify headers
        headers = []
        section = ""
        subsection = ""
        
        for unit in units:
            if unit['type'] == 'section':
                section = unit.get('title', '')
                headers.append(section)
            elif unit['type'] == 'subsection':
                subsection = unit.get('title', '')
                headers.append(subsection)
            elif unit['type'] == 'article':
                headers.append(f"ماده {unit.get('number', '')}")
            elif unit['type'] == 'table':
                table_title = unit.get('table_title', f"جدول {unit.get('table_index', '')}")
                headers.append(table_title)
        
        # Content analysis
        has_technical_terms = self._has_technical_terms(text)
        english_word_count = len(re.findall(r'\b[A-Za-z][A-Za-z0-9._@/#&-]*\b', text))
        semantic_score = self._calculate_semantic_score(text, units)
        
        # Table information (if present)
        table_info = None
        if has_table:
            for unit in units:
                if unit['type'] == 'table':
                    table_info = TableMetadata(
                        format=unit.get('format', 'markdown'),
                        rows=unit.get('rows', 0),
                        columns=unit.get('columns', 0),
                        has_header=unit.get('has_header', True),
                        table_index=unit.get('table_index', 0),
                        sample_data=unit.get('sample_data', [])
                    )
                    break
        
        # Determine language
        language = 'fa'
        if language_info.get('is_mixed', False):
            language = 'fa-en'
        elif language_info.get('dominant_language') == 'english':
            language = 'en'
        
        # Create metadata
        chunk_metadata = ChunkMetadata(
            chunk_id=f"{doc_id}_chunk_{index:04d}",
            document_id=doc_id,
            chunk_type=chunk_type,
            chunk_index=index,
            token_count=self.count_tokens(text),
            language=language,
            section=section,
            subsection=subsection,
            headers=headers,
            has_technical_terms=has_technical_terms,
            english_word_count=english_word_count,
            semantic_score=semantic_score,
            contains_table=has_table,
            table_info=table_info
        )
        
        return DocumentChunk(
            text=text,
            metadata=chunk_metadata
        )
    
    def _evaluate_chunking_quality(self, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        """Evaluate chunking quality."""
        if not chunks:
            return {'error': 'No chunks'}
        
        total_chunks = len(chunks)
        token_counts = [c.metadata.token_count for c in chunks]
        semantic_scores = [c.metadata.semantic_score for c in chunks]
        
        avg_tokens = sum(token_counts) / total_chunks
        avg_score = sum(semantic_scores) / total_chunks
        
        # Distribution statistics
        small_chunks = sum(1 for t in token_counts if t < 150)
        optimal_chunks = sum(1 for t in token_counts if 150 <= t <= 800)
        large_chunks = sum(1 for t in token_counts if t > 800)
        
        chunks_with_headers = sum(1 for c in chunks if c.metadata.headers)
        chunks_with_tech = sum(1 for c in chunks if c.metadata.has_technical_terms)
        chunks_with_tables = sum(1 for c in chunks if c.metadata.contains_table)
        
        # Table analysis
        table_chunks = [c for c in chunks if c.metadata.contains_table]
        table_stats = {}
        if table_chunks:
            table_stats = {
                'table_count': len(table_chunks),
                'avg_table_rows': sum(t.metadata.table_info.rows for t in table_chunks if t.metadata.table_info) / len(table_chunks),
                'table_formats': {}
            }
            
            # Table formats
            for chunk in table_chunks:
                if chunk.metadata.table_info:
                    fmt = chunk.metadata.table_info.format
                    table_stats['table_formats'][fmt] = table_stats['table_formats'].get(fmt, 0) + 1
        
        return {
            'total_chunks': total_chunks,
            'avg_tokens_per_chunk': round(avg_tokens, 1),
            'avg_semantic_score': round(avg_score, 2),
            'token_distribution': {
                'small (<150)': f"{small_chunks} ({small_chunks/total_chunks:.1%})",
                'optimal (150-800)': f"{optimal_chunks} ({optimal_chunks/total_chunks:.1%})",
                'large (>800)': f"{large_chunks} ({large_chunks/total_chunks:.1%})",
            },
            'quality_indicators': {
                'chunks_with_headers': f"{chunks_with_headers/total_chunks:.1%}",
                'chunks_with_tech_terms': f"{chunks_with_tech/total_chunks:.1%}",
                'chunks_with_tables': f"{chunks_with_tables/total_chunks:.1%}",
                'chunks_with_high_score': f"{sum(1 for s in semantic_scores if s >= 0.7)/total_chunks:.1%}",
            },
            'table_statistics': table_stats
        }
    
    # ==================== Other Strategies ====================
    
    def _semantic_chunking(self, doc_id: str, text: str,
                          semantic_units: List[Dict[str, Any]],
                          language_info: Dict[str, Any]) -> List[DocumentChunk]:
        """Semantic strategy."""
        logger.info("Using semantic strategy")
        
        chunks = []
        current_chunk_text = ""
        current_headers = []
        chunk_index = 0
        
        # Split by paragraphs
        paragraphs = re.split(r'\n\s*\n', text)
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_tokens = self.count_tokens(para)
            
            # Identify headers
            is_header = False
            for pattern in [self.compiled_patterns['section'], 
                          self.compiled_patterns['subsection'],
                          self.compiled_patterns['article']]:
                if pattern.match(para):
                    current_headers.append(para)
                    is_header = True
                    break
            
            if is_header:
                # Save previous chunk
                if current_chunk_text:
                    chunk = self._create_chunk(
                        doc_id, current_chunk_text, chunk_index,
                        [], language_info, ChunkType.TEXT
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_chunk_text = ""
            else:
                # Add paragraph
                if current_chunk_text:
                    new_text = current_chunk_text + "\n\n" + para
                    if self.count_tokens(new_text) <= self.config['chunk_size_tokens']:
                        current_chunk_text = new_text
                    else:
                        # Save current chunk
                        chunk = self._create_chunk(
                            doc_id, current_chunk_text, chunk_index,
                            [], language_info, ChunkType.TEXT
                        )
                        chunks.append(chunk)
                        chunk_index += 1
                        
                        # Start new chunk
                        current_chunk_text = para
                else:
                    current_chunk_text = para
        
        # Save last chunk
        if current_chunk_text:
            chunk = self._create_chunk(
                doc_id, current_chunk_text, chunk_index,
                [], language_info, ChunkType.TEXT
            )
            chunks.append(chunk)
        
        return chunks
    
    def _token_window_chunking(self, doc_id: str, text: str,
                              language_info: Dict[str, Any]) -> List[DocumentChunk]:
        """Token window strategy."""
        logger.info("Using token window strategy")
        
        chunks = []
        chunk_size = self.config['chunk_size_tokens']
        overlap = self.config['chunk_overlap_tokens']
        
        sentences = self._split_into_sentences(text)
        
        current_chunk = []
        current_tokens = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            if current_tokens + sentence_tokens > chunk_size and current_chunk:
                # Save current chunk
                chunk_text = "\n".join(current_chunk)
                chunk = self._create_chunk(
                    doc_id, chunk_text, chunk_index,
                    [], language_info, ChunkType.TEXT
                )
                chunks.append(chunk)
                chunk_index += 1
                
                # Start new chunk with overlap
                if overlap > 0:
                    overlap_sentences = self._get_overlap_sentences(current_chunk, overlap)
                    current_chunk = overlap_sentences + [sentence]
                    current_tokens = sum(self.count_tokens(s) for s in current_chunk)
                else:
                    current_chunk = [sentence]
                    current_tokens = sentence_tokens
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens
        
        # Save last chunk
        if current_chunk:
            chunk_text = "\n".join(current_chunk)
            chunk = self._create_chunk(
                doc_id, chunk_text, chunk_index,
                [], language_info, ChunkType.TEXT
            )
            chunks.append(chunk)
        
        return chunks
    
    def _hierarchical_chunking(self, doc_id: str, text: str,
                              semantic_units: List[Dict[str, Any]],
                              language_info: Dict[str, Any]) -> List[DocumentChunk]:
        """Hierarchical strategy."""
        logger.info("Using hierarchical strategy")
        # Simplified implementation
        return self._hybrid_chunking_with_tables(doc_id, text, semantic_units, language_info)


# ==================== SimpleTokenizer ====================

class SimpleTokenizer:
    """Simple tokenizer."""
    
    def __init__(self, token_ratio: float = 1.3):
        self.token_ratio = token_ratio
    
    def count_tokens(self, text: str) -> int:
        """Approximate token count."""
        words = re.findall(r'\S+', text)
        
        english_chars = sum(1 for c in text if 'A' <= c <= 'z')
        persian_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        
        english_factor = 1.3
        persian_factor = 2.0
        
        english_tokens = english_chars / 4 * english_factor
        persian_tokens = persian_chars / 3 * persian_factor
        
        return int(english_tokens + persian_tokens) + len(words) // 3


# ==================== Test ====================

def test_chunker_with_tables():
    """Test chunking with tables."""
    print("🧪 Testing IndustrialChunker with table support")
    print("=" * 70)
    
    # Sample text with tables
    sample_text = """
    # فصل اول: سیستم‌ها
    
    این فصل به معرفی سیستم می‌پردازد.
    
    ## بخش 1.1: مشخصات فنی
    
    جدول 1: مشخصات سرور پایه
    
    | کامپوننت | مقدار | واحد | توضیحات |
    |----------|------|------|---------|
    | CPU | Intel Xeon E5 | Core | پردازنده سرور |
    | RAM | 64 | GB | حافظه رم |
    | Storage | 2 | TB | فضای ذخیره‌سازی |
    | Network | 10 | Gbps | سرعت شبکه |
    | OS | Ubuntu 22.04 | - | سیستم عامل |
    
    این جدول حداقل نیازمندی‌ها را مشخص می‌کند.
    
    جدول 2: لیست کاربران سیستم
    
    | ID | نام | نقش | بخش | آخرین ورود |
    |----|-----|-----|-----|-----------|
    | 1 | علی احمدی | مدیر | IT | 1402/10/15 |
    | 2 | سارا محمدی | توسعه‌دهنده | Dev | 1402/10/16 |
    | 3 | رضا کریمی | تحلیل‌گر | Data | 1402/10/14 |
    | 4 | مینا جعفری | مدیر | HR | 1402/10/17 |
    | 5 | محسن نظری | توسعه‌دهنده | Dev | 1402/10/15 |
    | 6 | فاطمه حسینی | تحلیل‌گر | Data | 1402/10/16 |
    | 7 | احمد مرادی | مدیر | Finance | 1402/10/14 |
    | 8 | زهرا رضایی | توسعه‌دهنده | Dev | 1402/10/17 |
    | 9 | کاظم علی‌زاده | تحلیل‌گر | Data | 1402/10/15 |
    | 10 | نرگس سلیمانی | مدیر | Marketing | 1402/10/16 |
    | 11 | محمد رضایی | توسعه‌دهنده | Dev | 1402/10/18 |
    | 12 | سمیه محمدی | تحلیل‌گر | Data | 1402/10/17 |
    | 13 | حسین کریمی | مدیر | Sales | 1402/10/16 |
    | 14 | مرضیه احمدی | توسعه‌دهنده | Dev | 1402/10/15 |
    | 15 | جواد نظری | تحلیل‌گر | Data | 1402/10/18 |
    | 16 | زینب جعفری | مدیر | Support | 1402/10/17 |
    | 17 | مهدی مرادی | توسعه‌دهنده | Dev | 1402/10/16 |
    | 18 | سعید رضایی | تحلیل‌گر | Data | 1402/10/15 |
    | 19 | ندا سلیمانی | مدیر | QA | 1402/10/18 |
    | 20 | پویا علی‌زاده | توسعه‌دهنده | Dev | 1402/10/17 |
    
    این جدول 20 کاربر را نشان می‌دهد.
    
    ## بخش 1.2: APIهای اصلی
    
    جدول زیر APIهای اصلی سیستم را نشان می‌دهد:
    
    | Endpoint | Method | Description | Parameters |
    |----------|--------|-------------|------------|
    | /api/v1/users | GET | لیست کاربران | page, limit |
    | /api/v1/users | POST | ایجاد کاربر | name, email, role |
    | /api/v1/users/{id} | GET | دریافت کاربر | id |
    | /api/v1/users/{id} | PUT | به‌روزرسانی کاربر | id, data |
    | /api/v1/users/{id} | DELETE | حذف کاربر | id |
    
    تمام APIها از JWT برای احراز هویت استفاده می‌کنند.
    """
    
    # Different configurations
    configs = [
        {
            'name': 'Table-aware',
            'config': {
                'strategy': ChunkingStrategy.TABLE_AWARE,
                'chunk_size_tokens': 1500,
                'chunk_overlap_tokens': 0,
                'max_table_rows_per_chunk': 50
            }
        },
        {
            'name': 'Hybrid (recommended)',
            'config': {
                'strategy': ChunkingStrategy.HYBRID,
                'chunk_size_tokens': 600,
                'chunk_overlap_tokens': 100
            }
        }
    ]
    
    for config_info in configs:
        print(f"\n🔧 Configuration: {config_info['name']}")
        print("-" * 40)
        
        chunker = IndustrialChunker(config=config_info['config'])
        
        chunked_doc = chunker.chunk_document("test_doc_with_tables", sample_text)
        
        print(f"📊 Total chunks: {len(chunked_doc.chunks)}")
        print(f"📊 Average tokens: {chunked_doc.quality_metrics['avg_tokens_per_chunk']}")
        print(f"📊 Semantic score: {chunked_doc.quality_metrics['avg_semantic_score']}")
        
        # Show table chunks
        table_chunks = [c for c in chunked_doc.chunks if c.metadata.contains_table]
        print(f"📋 Number of table chunks: {len(table_chunks)}")
        
        for i, chunk in enumerate(table_chunks[:2]):
            print(f"\n  Chunk {i+1} (table):")
            print(f"    ID: {chunk.metadata.chunk_id}")
            print(f"    Type: {chunk.metadata.chunk_type.value}")
            print(f"    Tokens: {chunk.metadata.token_count}")
            print(f"    Rows: {chunk.metadata.table_info.rows if chunk.metadata.table_info else 'N/A'}")
            print(f"    Headers: {', '.join(chunk.metadata.headers[:2])}")
            print(f"    Preview: {chunk.text[:80]}...")
    
    print("\n" + "=" * 70)
    print("✅ Chunking with tables test completed")

if __name__ == "__main__":
    test_chunker_with_tables()