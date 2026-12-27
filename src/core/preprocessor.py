#!/usr/bin/env python3
# preprocessor.py - نهایی و کارآمد (آخرین نسخه ۱۴۰۳/۱۲/۰۶)
# پردازشگر پیشرفته اسناد فارسی با پشتیبانی کامل از جداول و متون ترکیبی

import os
import re
import json
import logging
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from enum import Enum
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ==================== تنظیمات لاگ‌گیری ====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('preprocessor.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ===== تشخیص کتابخانه‌های مورد نیاز =====
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    Document = None
    logger.warning("⚠️ python-docx نصب نیست - برای پردازش فایل‌های Word نیاز است")

try:
    import pypdf
    PDF_AVAILABLE = True
except ImportError:
    try:
        import PyPDF2 as pypdf
        PDF_AVAILABLE = True
    except ImportError:
        PDF_AVAILABLE = False
        logger.warning("⚠️ pypdf نصب نیست - برای پردازش PDF نیاز است")

try:
    import fitz  # PyMuPDF
    FITZ_AVAILABLE = True
    logger.info("✅ PyMuPDF نصب است - برای PDFهای فارسی بهینه است")
except ImportError:
    FITZ_AVAILABLE = False
    logger.info("📄 PyMuPDF نصب نیست (اختیاری)")

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logger.warning("⚠️ pdfplumber نصب نیست - برای استخراج جداول PDF نیاز است")

try:
    import pytesseract
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
    if os.name == 'nt':
        pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    logger.info("✅ کتابخانه‌های OCR نصب هستند")
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("⚠️ pytesseract یا pdf2image نصب نیست - OCR غیرفعال است")

# ==================== JSON Encoder سفارشی ====================
class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, datetime):
            return obj.isoformat()
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        return super().default(obj)

# ==================== ساختارهای داده ====================
class DocumentType(Enum):
    LAW = "قانون"
    REGULATION = "آیین‌نامه"
    DIRECTIVE = "دستورالعمل"
    REPORT = "گزارش"
    CONTRACT = "قرارداد"
    UNKNOWN = "ناشناخته"

@dataclass
class TableCell:
    row: int
    col: int
    content: str
    rowspan: int = 1
    colspan: int = 1
    metadata: Dict[str, Any] = None

@dataclass
class Table:
    table_id: str
    caption: str = ""
    rows: List[List[TableCell]] = None
    headers: List[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.rows is None:
            self.rows = []
        if self.metadata is None:
            self.metadata = {}
        if self.headers is None:
            self.headers = []
    
    def to_html(self) -> str:
        html = f'<table id="{self.table_id}">\n'
        if self.caption:
            html += f'<caption>{self.caption}</caption>\n'
        if self.headers:
            html += '<thead>\n<tr>\n'
            for header in self.headers:
                html += f'<th>{header}</th>\n'
            html += '</tr>\n</thead>\n'
        html += '<tbody>\n'
        for row in self.rows:
            html += '<tr>\n'
            for cell in row:
                rowspan_attr = f' rowspan="{cell.rowspan}"' if cell.rowspan > 1 else ''
                colspan_attr = f' colspan="{cell.colspan}"' if cell.colspan > 1 else ''
                html += f'<td{rowspan_attr}{colspan_attr}>{cell.content}</td>\n'
            html += '</tr>\n'
        html += '</tbody>\n</table>'
        return html
    
    def to_markdown(self) -> str:
        """تبدیل جدول به Markdown به همراه عنوان"""
        if not self.rows:
            return ""
        
        # اضافه کردن عنوان جدول به عنوان هدر سطح ۳
        md = ""
        if self.caption:
            md += f"### {self.caption}\n\n"
        
        # ساخت سرستون‌ها
        num_cols = max(len(row) for row in self.rows)
        headers = self.headers or [f"ستون {i+1}" for i in range(num_cols)]
        md += "| " + " | ".join(headers) + " |\n"
        md += "| " + " | ".join(["---"] * num_cols) + " |\n"
        
        # اضافه کردن ردیف‌ها
        for row in self.rows:
            row_data = []
            for cell in row:
                row_data.append(cell.content.replace("|", "\\|"))
            while len(row_data) < num_cols:
                row_data.append("")
            md += "| " + " | ".join(row_data) + " |\n"
        
        return md

@dataclass
class LegalStructure:
    chapters: List[Dict[str, Any]]
    articles: List[Dict[str, Any]]
    tables: List[Table]
    references: List[Dict[str, Any]]
    metadata: Dict[str, Any]

@dataclass
class PreprocessedDocument:
    document_id: str
    original_text: str
    normalized_text: str
    file_type: str
    file_path: str
    tables: List[Table]
    legal_structure: Optional[LegalStructure]
    language_analysis: Dict[str, Any]
    technical_terms: Dict[str, List[str]]
    processing_metadata: Dict[str, Any]
    
    @property
    def text(self) -> str:
        return self.normalized_text
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'document_id': self.document_id,
            'original_text': self.original_text,
            'normalized_text': self.normalized_text,
            'file_type': self.file_type,
            'file_path': self.file_path,
            'tables_count': len(self.tables),
            'tables': [{
                'table_id': table.table_id,
                'caption': table.caption,
                'rows': len(table.rows),
                'headers': table.headers,
                'html_preview': table.to_html()[:300] + "..." if len(table.to_html()) > 300 else table.to_html()
            } for table in self.tables],
            'legal_structure': {
                'chapters': self.legal_structure.chapters if self.legal_structure else [],
                'articles': self.legal_structure.articles if self.legal_structure else [],
                'total_articles': len(self.legal_structure.articles) if self.legal_structure else 0,
                'references': self.legal_structure.references if self.legal_structure else []
            } if self.legal_structure else None,
            'language_analysis': self.language_analysis,
            'technical_terms': self.technical_terms,
            'processing_metadata': self.processing_metadata
        }
    
    def save_to_file(self, output_path: str, format: str = 'json'):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if format == 'json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=2, cls=CustomJSONEncoder)
            logger.info(f"💾 سند پیش‌پردازش شده ذخیره شد: {output_path}")
        elif format == 'txt':
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"=== سند پیش‌پردازش شده ===\n")
                f.write(f"شناسه سند: {self.document_id}\n")
                f.write(f"نوع فایل: {self.file_type}\n")
                f.write(f"مسیر فایل: {self.file_path}\n")
                f.write(f"تعداد جداول: {len(self.tables)}\n")
                f.write(f"زبان غالب: {self.language_analysis.get('dominant_language', 'نامشخص')}\n")
                f.write(f"\n=== متن نرمال‌شده ===\n")
                f.write(self.normalized_text[:5000] + ("..." if len(self.normalized_text) > 5000 else ""))
            logger.info(f"💾 سند متنی ذخیره شد: {output_path}")

# ==================== پردازشگر فارسی پیشرفته ====================
class AdvancedPersianProcessor:
    
    LEGAL_PATTERNS = {
        'chapter': r'(?:^|#+\s*)فصل\s*(?:[اولدهمچهارسی]+|\d+)[\:\-\.]?\s*(.+)',
        'section': r'(?:^|#+\s*)بخش\s*(?:[اولدهمچهارسی]+|\d+)[\:\-\.]?\s*(.+)',
        'article': r'(?:^|#+\s*)ماده\s*(\d+)[\:\-\.]?\s*(.+)',
        'paragraph': r'^\(([آ-یa-z])\)\s*(.+)$',
        'note': r'(?:^|#+\s*)تبصره\s*(\d*)[\:\-\.]?\s*(.+)',
        'table_start': r'^(?:جدول|Table)\s*([\d\.]*)[:\-]?\s*(.+)$',
        'table_end': r'^(?:پایان\s*جدول|End\s*of\s*Table)',
        'law_reference': r'قانون\s+(.+?)\s+مصوب\s+(\d{1,2}/\d{1,2}/\d{4})',
        'subsection': r'(?:^|#+\s*)زیربخش\s*(?:[اولدهمچهارسی]+|\d+)[\:\-\.]?\s*(.+)',
        'english_article': r'(?:^|#+\s*)Article\s*(\d+)[\:\-\.]?\s*(.+)',
        'english_chapter': r'(?:^|#+\s*)Chapter\s*(?:[IVXLCDM]+|\d+)[\:\-\.]?\s*(.+)',
        'english_section': r'(?:^|#+\s*)Section\s*(?:[IVXLCDM]+|\d+)[\:\-\.]?\s*(.+)',
    }
    
    CHAR_NORMALIZATION = {
        'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ؤ': 'و', 'ئ': 'ی',
        'أ': 'ا', 'إ': 'ا', 'آ': 'آ', 'ة': 'ه', 'ۀ': 'ه',
        '؛': ';', '،': ',', '؟': '?', '٬': ',', '٫': '.',
        '٪': '%', 'ـ': '',
        'ً': '', 'ٌ': '', 'ٍ': '', 'َ': '', 'ُ': '', 'ِ': '',
        'ّ': '', 'ْ': '', 'ٰ': '',
    }
    
    NUMBER_MAP = str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧۸۹', '01234567890123456789')
    
    COMMON_ENGLISH_TERMS = {
        'pdf', 'docx', 'xml', 'json', 'api', 'http', 'https', 'www',
        'email', 'url', 'ip', 'cpu', 'ram', 'gb', 'mb', 'kb', 'tb',
        'usa', 'uk', 'eu', 'un', 'who', 'unicef', 'iso', 'ieee',
        'apple', 'microsoft', 'google', 'samsung', 'iphone', 'android',
        'windows', 'linux', 'macos', 'python', 'java', 'javascript',
        'html', 'css', 'sql', 'nosql', 'ai', 'ml', 'iot', 'bigdata',
        'rest', 'soap', 'graphql', 'docker', 'kubernetes', 'aws',
        'azure', 'gcp', 'vpn', 'cdn', 'ssl', 'tls', 'ssh', 'ftp',
        'rag', 'retrieval', 'augmented', 'generation', 'gpt', 'claude',
        'llama', 'openai', 'anthropic', 'postgresql', 'pinecone', 'weaviate',
        'vector', 'embedding', 'chroma', 'milvus', 'qdrant', 'elasticsearch',
        'opensearch', 'logstash', 'kibana', 'jwt', 'oauth', 'openid',
        'swagger', 'fastapi', 'flask', 'django', 'react', 'vue', 'angular',
        'nodejs', 'typescript', 'mongodb', 'redis', 'kafka', 'rabbitmq',
        'grpc', 'protobuf', 'graphql', 'restful', 'soap', 'websocket',
        'microservice', 'microservices', 'kubernetes', 'helm', 'terraform',
        'ansible', 'jenkins', 'gitlab', 'github', 'bitbucket', 'dockerhub'
    }
    
    def __init__(self):
        try:
            from hazm import Normalizer, word_tokenize, sent_tokenize
            self.normalizer = Normalizer()
            self.word_tokenizer = word_tokenize
            self.sentence_tokenizer = sent_tokenize
            self.hazm_available = True
        except ImportError:
            self.hazm_available = False
            logger.warning("⚠️ hazm در دسترس نیست")
        
        self._compile_patterns()
        self.legal_stopwords = {
            'به', 'در', 'با', 'از', 'که', 'این', 'است', 'را',
            'برای', 'تا', 'یا', 'هم', 'یک', 'هر', 'همه', 'آن',
            'شود', 'می‌شود', 'می‌گردد', 'خواهد شد'
        }
    
    def _compile_patterns(self):
        self.compiled_patterns = {}
        for key, pattern in self.LEGAL_PATTERNS.items():
            try:
                self.compiled_patterns[key] = re.compile(pattern, re.MULTILINE | re.UNICODE)
            except re.error as e:
                logger.error(f"خطا در کامپایل الگوی {key}: {e}")
    
    def normalize_text(self, text: str, preserve_structure: bool = True) -> str:
        if not text:
            return ""
        text = text.translate(self.NUMBER_MAP)
        # حفاظت از اصطلاحات فنی
        tech_placeholders = {}
        complex_tech_patterns = [
            (r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:\.[a-zA-Z]{2,})?', 'EMAIL'),
            (r'https?://(?:www\.)?[-\w@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-\w()@:%_\+.~#?&//=]*)', 'URL'),
            (r'(?:[A-Za-z]:)?(?:[\\/][\w\.\-\s]+)+[\\/]?', 'PATH'),
            (r'\bv?\d+\.\d+(?:\.\d+)*(?:[-\w_]*)?\b', 'VERSION'),
            (r'\b(?:[A-Z]{2,}\.)+[A-Z]{2,}\b', 'DOT_ACRONYM'),
            (r'\.[a-zA-Z]{2,}(?:\.[a-zA-Z]{2,})?\b', 'EXTENSION'),
            (r'\b(?:[A-Z][a-z]+(?:-[A-Z][a-z]+)+)\b', 'COMPOUND_TERM'),
            (r'\b(?:[A-Z]{2,}(?:-\d+)?)\b', 'ACRONYM'),
            (r'\b[A-Za-z]+-\d+\b', 'WORD_WITH_NUMBER'),
            (r'\d+\.\d+%?', 'DECIMAL_NUMBER'),
            (r'\$\d+\.\d+', 'CURRENCY'),
        ]
        def save_complex_tech(match, prefix):
            term = match.group()
            placeholder = f"__{prefix}_{len(tech_placeholders)}__"
            tech_placeholders[placeholder] = term
            return placeholder
        for pattern, prefix in complex_tech_patterns:
            text = re.sub(pattern, lambda m: save_complex_tech(m, prefix), text, flags=re.IGNORECASE)
        
        # حفاظت از کلمات انگلیسی ساده
        english_pattern = r'\b[A-Za-z][A-Za-z0-9._@/#&+\-]*\b'
        english_terms = {}
        def save_english(match):
            term = match.group()
            if any(term in ph for ph in tech_placeholders.values()):
                return term
            if (len(term) > 1 and re.match(r'^[A-Za-z]', term) and
                (term.lower() in self.COMMON_ENGLISH_TERMS or re.search(r'[A-Za-z]{2,}', term))):
                placeholder = f"\uFFF0ENG{len(english_terms)}\uFFF1"
                english_terms[placeholder] = term
                return placeholder
            return term
        text = re.sub(english_pattern, save_english, text)
        
        # نرمال‌سازی نویسه‌های فارسی
        for old_char, new_char in self.CHAR_NORMALIZATION.items():
            if old_char:
                text = text.replace(old_char, new_char)
        
        # بازگرداندن placeholderها
        for placeholder, term in {**tech_placeholders, **english_terms}.items():
            text = text.replace(placeholder, term)
        
        # نرمال‌سازی فاصله‌ها
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        text = re.sub(r'\s+([,،;؛.?!؟])', r'\1', text)
        text = re.sub(r'([,،;؛.?!؟])([آ-یa-zA-Z])', r'\1 \2', text)
        return text.strip()
    
    def analyze_mixed_text(self, text: str) -> Dict[str, Any]:
        if not text:
            return {'english_words': [], 'english_word_count': 0, 'persian_char_count': 0, 'english_char_count': 0, 'total_chars': 0, 'persian_ratio': 0.0, 'english_ratio': 0.0, 'mixed_ratio': 0.0, 'is_mixed': False, 'dominant_language': 'unknown', 'urls': [], 'emails': []}
        url_pattern = r'https?://(?:www\.)?[-\w@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-\w()@:%_\+.~#?&//=]*)'
        urls = re.findall(url_pattern, text)
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        emails = re.findall(email_pattern, text)
        cleaned_text = re.sub(url_pattern, ' ', text)
        cleaned_text = re.sub(email_pattern, ' ', cleaned_text)
        english_pattern = r'\b[A-Za-z][A-Za-z0-9._@/#&+\-]*\b'
        english_words = re.findall(english_pattern, cleaned_text)
        english_words = [w for w in english_words if len(w) > 1]
        persian_chars = 0
        english_chars = 0
        for c in text:
            if '\u0600' <= c <= '\u06FF' or '\uFB50' <= c <= '\uFDFF' or '\uFE70' <= c <= '\uFEFF':
                persian_chars += 1
            elif 'a' <= c <= 'z' or 'A' <= c <= 'Z':
                english_chars += 1
        total_language_chars = persian_chars + english_chars
        if total_language_chars == 0:
            persian_ratio = english_ratio = mixed_ratio = 0.0
            dominant = 'unknown'
        else:
            persian_ratio = persian_chars / total_language_chars
            english_ratio = english_chars / total_language_chars
            mixed_ratio = min(persian_ratio, english_ratio)
            if persian_ratio > english_ratio:
                dominant = 'persian'
            elif english_ratio > persian_ratio:
                dominant = 'english'
            else:
                dominant = 'mixed'
        is_mixed = persian_chars > 0 and english_chars > 0
        return {
            'english_words': english_words,
            'english_word_count': len(english_words),
            'persian_char_count': persian_chars,
            'english_char_count': english_chars,
            'total_chars': total_language_chars,
            'persian_ratio': round(persian_ratio, 4),
            'english_ratio': round(english_ratio, 4),
            'mixed_ratio': round(mixed_ratio, 4),
            'is_mixed': is_mixed,
            'dominant_language': dominant,
            'urls': urls,
            'emails': emails,
            'url_count': len(urls),
            'email_count': len(emails)
        }
    
    def extract_technical_terms(self, text: str) -> Dict[str, List[str]]:
        patterns = {
            'acronyms': r'\b[A-Z]{2,}\b',
            'tech_terms': r'\b(?:JavaScript|TypeScript|PowerPoint|WordPress)\b',
            'version_numbers': r'\bv?\d+\.\d+(?:\.\d+)*\b',
            'file_extensions': r'\.(?:pdf|docx?|xlsx?|pptx?|txt|py|js|java|cpp|html|css|sql|json|xml)\b',
        }
        results = {}
        for category, pattern in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                results[category] = list(set(matches))
        product_pattern = r'\b(?:Apple|Samsung|Microsoft|Google|Amazon|IBM|Oracle)\s+[\w\s]+\b'
        products = re.findall(product_pattern, text, re.IGNORECASE)
        if products:
            results['products'] = products
        standard_pattern = r'\b(?:ISO|IEEE|ANSI|RFC)\s+\d+(?:[.-]\d+)*\b'
        standards = re.findall(standard_pattern, text, re.IGNORECASE)
        if standards:
            results['standards'] = standards
        protocol_pattern = r'\b(?:HTTP|HTTPS|FTP|SSH|SSL|TLS|TCP|IP|UDP)\b'
        protocols = re.findall(protocol_pattern, text, re.IGNORECASE)
        if protocols:
            results['protocols'] = protocols
        return results
    
    def extract_legal_structure(self, text: str) -> LegalStructure:
        import re
        chapters = []
        articles = []
        references = []
        chapter_matches = self.compiled_patterns['chapter'].finditer(text)
        for match in chapter_matches:
            chapter_text = match.group(0).strip()
            chapter_title = match.group(1).strip() if match.group(1) else ""
            chapters.append({
                'number': self._extract_chapter_number(chapter_text),
                'title': chapter_title,
                'line': text[:match.start()].count('\n'),
                'start_pos': match.start(),
                'articles': []
            })
        article_pattern = re.compile(r'ماده\s*(\d+)[:\.]?\s*(.+?)(?=(?:ماده\s*\d+|فصل\s+|$))', re.DOTALL | re.UNICODE)
        article_matches = list(article_pattern.finditer(text))
        for match in article_matches:
            article_num = match.group(1)
            article_text = match.group(2).strip()
            if len(article_text) < 5:
                continue
            article_text = re.sub(r'\s+', ' ', article_text)
            paragraphs = []
            para_pattern = re.compile(r'\(([آ-یa-z])\)\s*([^\(]+?)(?=\([آ-یa-z]\)|$)', re.DOTALL)
            para_matches = para_pattern.finditer(article_text)
            for para_match in para_matches:
                para_num = para_match.group(1)
                para_text = para_match.group(2).strip()
                if para_text:
                    paragraphs.append({'number': para_num, 'text': para_text, 'word_count': len(para_text.split())})
            notes = []
            note_pattern = re.compile(r'تبصره\s*(\d*)[:\.]?\s*(.+?)(?=(?:تبصره\s*\d+|$))', re.DOTALL)
            note_matches = note_pattern.finditer(article_text)
            for note_match in note_matches:
                note_num = note_match.group(1) or str(len(notes) + 1)
                note_text = note_match.group(2).strip()
                if note_text:
                    notes.append({'number': note_num, 'text': note_text})
            current_chapter = None
            for chapter in chapters:
                if chapter['start_pos'] < match.start():
                    current_chapter = chapter
                else:
                    break
            article_data = {
                'number': article_num,
                'title': article_text[:100],
                'full_text': article_text,
                'line': text[:match.start()].count('\n'),
                'start_pos': match.start(),
                'paragraphs': paragraphs,
                'notes': notes,
                'chapter': current_chapter['number'] if current_chapter else None,
                'char_count': len(article_text),
                'word_count': len(article_text.split()),
                'paragraph_count': len(paragraphs),
                'note_count': len(notes)
            }
            articles.append(article_data)
            if current_chapter:
                current_chapter['articles'].append(article_num)
        ref_matches = self.compiled_patterns['law_reference'].finditer(text)
        for match in ref_matches:
            references.append({
                'law_name': match.group(1),
                'date': match.group(2),
                'line': text[:match.start()].count('\n'),
                'text': match.group(0),
                'start_pos': match.start()
            })
        try:
            articles.sort(key=lambda x: int(x['number']) if x['number'].isdigit() else float('inf'))
        except:
            articles.sort(key=lambda x: x['number'])
        chapters.sort(key=lambda x: x['start_pos'])
        metadata = {
            'total_chapters': len(chapters),
            'total_articles': len(articles),
            'total_paragraphs': sum(len(a['paragraphs']) for a in articles),
            'total_notes': sum(len(a['notes']) for a in articles),
            'total_references': len(references),
            'extraction_method': 'improved_regex',
            'text_length': len(text),
            'article_text_lengths': [len(a['full_text']) for a in articles],
            'avg_article_length': sum(len(a['full_text']) for a in articles) / len(articles) if articles else 0
        }
        return LegalStructure(
            chapters=chapters,
            articles=articles,
            tables=[],
            references=references,
            metadata=metadata
        )
    
    def _extract_chapter_number(self, text: str) -> str:
        text = re.sub(r'^#+\s*', '', text)
        num_match = re.search(r'\d+', text)
        if num_match:
            return num_match.group()
        roman_match = re.search(r'Chapter\s+([IVXLCDM]+)', text, re.IGNORECASE)
        if roman_match:
            return roman_match.group(1).upper()
        persian_numbers = [
            'یک', 'دو', 'سه', 'چهار', 'پنج', 'شش', 'هفت', 'هشت', 'نه', 'ده',
            'یازده', 'دوازده', 'سیزده', 'چهارده', 'پانزده', 'شانزده', 
            'هفده', 'هجده', 'نوزده', 'بیست',
            'اول', 'دوم', 'سوم', 'چهارم', 'پنجم', 'ششم', 
            'هفتم', 'هشتم', 'نهم', 'دهم'
        ]
        for persian_num in persian_numbers:
            if persian_num in text:
                return self._convert_persian_number(persian_num)
        return "نامشخص"
    
    def _convert_persian_number(self, persian_num: str) -> str:
        persian_to_latin = {
            'یک': '1', 'دو': '2', 'سه': '3', 'چهار': '4', 'پنج': '5',
            'شش': '6', 'هفت': '7', 'هشت': '8', 'نه': '9', 'ده': '10',
            'یازده': '11', 'دوازده': '12', 'سیزده': '13', 'چهارده': '14',
            'پانزده': '15', 'شانزده': '16', 'هفده': '17', 'هجده': '18',
            'نوزده': '19', 'بیست': '20',
            'اول': '1', 'دوم': '2', 'سوم': '3', 'چهارم': '4', 'پنجم': '5',
            'ششم': '6', 'هفتم': '7', 'هشتم': '8', 'نهم': '9', 'دهم': '10'
        }
        if persian_num.isdigit():
            return persian_num
        if re.match(r'^[IVXLCDM]+$', persian_num, re.IGNORECASE):
            return persian_num.upper()
        return persian_to_latin.get(persian_num, persian_num)
    
    def tokenize_with_context(self, text: str, context_size: int = 100) -> List[Dict[str, Any]]:
        cleaned_text = re.sub(r'__ENG_\d+__', ' ', text)
        sentence_pattern = r'[.!?؟]+'
        if self.hazm_available:
            try:
                sentences = self.sentence_tokenizer(cleaned_text)
            except:
                sentences = [s.strip() for s in re.split(sentence_pattern, cleaned_text) if s.strip()]
        else:
            sentences = [s.strip() for s in re.split(sentence_pattern, cleaned_text) if s.strip()]
        tokens = []
        current_pos = 0
        for sent_num, sentence in enumerate(sentences):
            word_pattern = r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFFA-Za-z0-9]+'
            words = re.findall(word_pattern, sentence)
            start_pos = cleaned_text.find(sentence, current_pos)
            if start_pos == -1:
                start_pos = current_pos
            end_pos = start_pos + len(sentence)
            current_pos = end_pos
            context_start = max(0, start_pos - context_size)
            context_end = min(len(cleaned_text), end_pos + context_size)
            context_before = cleaned_text[context_start:start_pos]
            context_after = cleaned_text[end_pos:context_end]
            english_chars = sum(1 for c in sentence if 'A' <= c <= 'z')
            persian_chars = sum(1 for c in sentence if '\u0600' <= c <= '\u06FF')
            english_words_in_sentence = [w for w in words if re.match(r'^[A-Za-z]', w)]
            tokens.append({
                'sentence_num': sent_num,
                'text': sentence,
                'words': words,
                'word_count': len(words),
                'english_words': english_words_in_sentence,
                'persian_words': [w for w in words if re.match(r'^[\u0600-\u06FF]', w)],
                'start_pos': start_pos,
                'end_pos': end_pos,
                'context_before': context_before[-context_size:] if context_before else "",
                'context_after': context_after[:context_size] if context_after else "",
                'language_info': {
                    'english_char_count': english_chars,
                    'persian_char_count': persian_chars,
                    'is_mixed': english_chars > 0 and persian_chars > 0,
                    'dominant': 'english' if english_chars > persian_chars else 'persian'
                }
            })
        return tokens

# ==================== استخراج‌کننده جداول ====================
class TableExtractor:
    def __init__(self):
        self.table_counter = 0
    
    def extract_tables_from_pdf(self, pdf_path: str) -> List[Table]:
        tables = []
        if not PDFPLUMBER_AVAILABLE:
            logger.error("pdfplumber برای استخراج جداول PDF لازم است")
            return tables
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    page_tables = page.extract_tables()
                    for table_num, table_data in enumerate(page_tables, 1):
                        if table_data and len(table_data) > 1:
                            table_id = f"table_{self.table_counter}"
                            self.table_counter += 1
                            table = self._convert_to_table_structure(table_data, table_id, page_num, table_num)
                            tables.append(table)
                            logger.info(f"📊 جدول {table_id} استخراج شد: {len(table.rows)} ردیف")
            return tables
        except Exception as e:
            logger.error(f"خطا در استخراج جداول PDF: {e}")
            return []
    
    def extract_tables_from_docx(self, docx_path: str) -> List[Table]:
        tables = []
        if not DOCX_AVAILABLE:
            logger.error("python-docx برای استخراج جداول Word لازم است")
            return tables
        try:
            doc = Document(docx_path)
            for table_num, docx_table in enumerate(doc.tables, 1):
                table_data = []
                for i, row in enumerate(docx_table.rows):
                    row_data = []
                    for j, cell in enumerate(row.cells):
                        cell_text = cell.text.strip()
                        if cell_text:
                            row_data.append(cell_text)
                    if row_data:
                        table_data.append(row_data)
                if len(table_data) > 1:
                    table_id = f"table_{self.table_counter}"
                    self.table_counter += 1
                    table = self._convert_to_table_structure(table_data, table_id, docx_path=docx_path, table_num=table_num)
                    tables.append(table)
                    logger.info(f"📊 جدول {table_id} استخراج شد: {len(table.rows)} ردیف")
            return tables
        except Exception as e:
            logger.error(f"خطا در استخراج جداول DOCX: {e}")
            return []
    
    def extract_tables_from_file(self, file_path: str) -> List[Table]:
        path = Path(file_path)
        suffix = path.suffix.lower()
        if suffix == '.pdf':
            return self.extract_tables_from_pdf(file_path)
        elif suffix in ['.docx', '.doc']:
            return self.extract_tables_from_docx(file_path)
        else:
            logger.warning(f"استخراج جداول برای فرمت {suffix} پشتیبانی نمی‌شود")
            return []
    
    def _convert_to_table_structure(self, table_data: List[List[str]], table_id: str, **metadata) -> Table:
        rows = []
        headers = []
        if table_data and len(table_data[0]) <= 10:
            headers = table_data[0]
            data_rows = table_data[1:]
        else:
            data_rows = table_data
        for i, row_data in enumerate(data_rows):
            row_cells = []
            for j, cell_content in enumerate(row_data):
                cell = TableCell(row=i, col=j, content=cell_content, metadata={'raw_length': len(cell_content)})
                row_cells.append(cell)
            if row_cells:
                rows.append(row_cells)
        table_metadata = {
            'extraction_method': 'auto',
            'source_file': metadata.get('docx_path') or metadata.get('pdf_path', 'unknown'),
            'page_num': metadata.get('page_num'),
            'original_rows': len(table_data),
            'original_cols': max(len(row) for row in table_data) if table_data else 0,
            **metadata
        }
        caption = self._extract_caption(table_data)
        return Table(table_id=table_id, caption=caption, rows=rows, headers=headers, metadata=table_metadata)
    
    def _extract_caption(self, table_data: List[List[str]]) -> str:
        if table_data and len(table_data[0]) == 1:
            potential_caption = table_data[0][0]
            if len(potential_caption) < 200 and any(keyword in potential_caption.lower() for keyword in ['جدول', 'table']):
                return potential_caption
        return ""

# ==================== کلاس اصلی Preprocessor ====================
class DocumentPreprocessor:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {
            'document_type': DocumentType.LAW,
            'normalization_level': 'advanced',
            'extract_tables': True,
            'preserve_structure': True,
            'support_english_terms': True,
            'preserve_technical_terms': True,
            'language_detection': 'auto',
        }
        self.processor = AdvancedPersianProcessor()
        self.table_extractor = TableExtractor()
        logger.info("🚀 پیش‌پردازشگر اسناد راه‌اندازی شد (بدون چانک‌بندی)")
    
    def preprocess_file(self, file_path: str, document_id: str = None) -> PreprocessedDocument:
        logger.info(f"📄 شروع پیش‌پردازش: {file_path}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"فایل یافت نشد: {file_path}")
        try:
            raw_text, file_type = self._read_file(file_path)
            if not raw_text or len(raw_text.strip()) < 50:
                raise ValueError("فایل خالی یا خیلی کوتاه است")
            logger.info(f"   فایل خوانده شد: {len(raw_text)} کاراکتر")
            
            language_analysis = self.processor.analyze_mixed_text(raw_text)
            logger.info(f"   تحلیل زبان: {language_analysis['dominant_language']} "
                       f"(فارسی: {language_analysis['persian_ratio']:.1%}, "
                       f"انگلیسی: {language_analysis['english_ratio']:.1%})")
            
            tables = []
            if self.config['extract_tables']:
                tables = self.table_extractor.extract_tables_from_file(file_path)
                logger.info(f"   {len(tables)} جدول استخراج شد")
                # --- حذف عنوان‌های تکراری از متن اصلی ---
                import re
                pattern = r'^\s*(?:جدول(?:\s+شماره)?|Table)\s*\d+[\.\-:]?\s*.*$'
                raw_text = re.sub(pattern, '', raw_text, flags=re.MULTILINE)
                if tables:
                    table_texts = []
                    for table in tables:
                        md = table.to_markdown()
                        if md:
                            table_texts.append(md)
                    if table_texts:
                        raw_text += "\n\n" + "\n\n---\n\n".join(table_texts)
                        logger.info(f"   {len(table_texts)} جدول به متن اضافه شد")
                        
            normalized_text = self.processor.normalize_text(raw_text, preserve_structure=self.config['preserve_structure'])
            logger.info(f"   متن نرمال‌سازی شد: {len(normalized_text)} کاراکتر")
            
            # if self.processor.hazm_available:
            #     try:
            #         sentences = self.processor.sentence_tokenizer(normalized_text)
            #         if len(sentences) > 1:
            #             normalized_text = '\n\n'.join(sentences)
            #             logger.info(f"   متن به {len(sentences)} جمله تقسیم و با خط جدید بازسازی شد")
            #     except Exception as e:
            #         logger.warning(f"⚠️ خطا در بازسازی جملات: {e}")
            # else:
            #     sentences = re.split(r'(?<=[.!?؟])\s+', normalized_text)
            #     if len(sentences) > 1:
            #         normalized_text = '\n\n'.join(sentences)
            #         logger.info(f"   متن با regex به {len(sentences)} بخش تقسیم شد")
            
            technical_terms = {}
            if self.config['preserve_technical_terms']:
                technical_terms = self.processor.extract_technical_terms(normalized_text)
                if technical_terms:
                    total_terms = sum(len(v) for v in technical_terms.values())
                    logger.info(f"   اصطلاحات فنی استخراج شد: {total_terms} مورد")
            
            legal_structure = None
            if self.config['preserve_structure']:
                legal_structure = self.processor.extract_legal_structure(normalized_text)
                logger.info(f"   ساختار استخراج شد: {len(legal_structure.articles)} ماده")
            
            if not document_id:
                document_id = f"doc_{os.path.basename(file_path)}_{hashlib.md5(file_path.encode()).hexdigest()[:8]}"
            
            preprocessed_doc = PreprocessedDocument(
                document_id=document_id,
                original_text=raw_text,
                normalized_text=normalized_text,
                file_type=file_type,
                file_path=file_path,
                tables=tables,
                legal_structure=legal_structure,
                language_analysis=language_analysis,
                technical_terms=technical_terms,
                processing_metadata={
                    'processing_time': datetime.now().isoformat(),
                    'config': {k: v.value if isinstance(v, Enum) else v for k, v in self.config.items()},
                    'original_size': len(raw_text),
                    'normalized_size': len(normalized_text),
                    'table_count': len(tables),
                    'has_legal_structure': legal_structure is not None,
                    'technical_term_count': sum(len(v) for v in technical_terms.values())
                }
            )
            logger.info(f"✅ پیش‌پردازش کامل شد")
            return preprocessed_doc
        except Exception as e:
            logger.error(f"❌ خطا در پیش‌پردازش {file_path}: {e}", exc_info=True)
            raise
    
    def _is_text_good_quality(self, text: str, persian_threshold: float = 0.5) -> bool:
        if not text or len(text.strip()) < 50:
            return False
        persian_chars = 0
        english_chars = 0
        for c in text:
            if '\u0600' <= c <= '\u06FF' or '\uFB50' <= c <= '\uFDFF' or '\uFE70' <= c <= '\uFEFF':
                persian_chars += 1
            elif 'a' <= c <= 'z' or 'A' <= c <= 'Z':
                english_chars += 1
        total = persian_chars + english_chars
        if total == 0:
            return False
        persian_ratio = persian_chars / total
        logger.info(f"📊 درصد حروف فارسی: {persian_ratio:.1%} (آستانه: {persian_threshold:.0%})")
        return persian_ratio >= persian_threshold
    
    def _ocr_pdf(self, file_path: str) -> Tuple[str, str]:
        if not OCR_AVAILABLE:
            raise ImportError("کتابخانه‌های OCR نصب نیستند")
        try:
            logger.info(f"🖼️ شروع OCR روی فایل: {file_path}")
            images = convert_from_path(file_path, dpi=300)
            text_parts = []
            for i, img in enumerate(images, 1):
                page_text = pytesseract.image_to_string(img, lang='fas+eng')
                if page_text.strip():
                    text_parts.append(f"--- صفحه {i} (OCR) ---\n{page_text}")
                else:
                    logger.warning(f"⚠️ صفحه {i} متنی استخراج نکرد")
            if text_parts:
                logger.info(f"✅ OCR با موفقیت انجام شد: {len(text_parts)} صفحه")
                return '\n'.join(text_parts), 'pdf_ocr'
            else:
                raise ValueError("OCR هیچ متنی استخراج نکرد")
        except Exception as e:
            logger.error(f"❌ خطا در OCR: {e}")
            raise
    
    def _process_pdf_with_pdfplumber(self, file_path: str) -> Tuple[str, str]:
        if not PDFPLUMBER_AVAILABLE:
            raise ImportError("pdfplumber نصب نیست")
        try:
            logger.info(f"📄 شروع پردازش PDF با pdfplumber: {file_path}")
            all_parts = []
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        page_text = self.processor.normalize_text(page_text)
                        all_parts.append(f"--- صفحه {page_num} ---\n{page_text}\n")
                    tables = page.extract_tables()
                    for table_idx, table_data in enumerate(tables, 1):
                        if table_data and len(table_data) > 1:
                            md_table = self._table_to_markdown(table_data)
                            if md_table:
                                all_parts.append(f"--- جدول {page_num}-{table_idx} ---\n{md_table}\n")
            if all_parts:
                combined_text = "\n".join(all_parts)
                logger.info(f"✅ PDF با pdfplumber پردازش شد: {len(all_parts)} بخش")
                return combined_text, 'pdf'
            else:
                raise ValueError("pdfplumber هیچ متنی استخراج نکرد")
        except Exception as e:
            logger.error(f"❌ خطا در پردازش PDF با pdfplumber: {e}")
            raise
    
    def _table_to_markdown(self, table_data: List[List[str]]) -> str:
        if not table_data or len(table_data) < 2:
            return ""
        num_cols = max(len(row) for row in table_data)
        headers = [str(cell) if cell else "" for cell in table_data[0]]
        while len(headers) < num_cols:
            headers.append("")
        md = "| " + " | ".join(headers) + " |\n"
        md += "| " + " | ".join(["---"] * num_cols) + " |\n"
        for row in table_data[1:]:
            row_data = [str(cell) if cell else "" for cell in row]
            while len(row_data) < num_cols:
                row_data.append("")
            md += "| " + " | ".join(row_data) + " |\n"
        return md
    
    def _read_file(self, file_path: str) -> Tuple[str, str]:
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix == '.pdf':
            # تلاش با pdfplumber
            if PDFPLUMBER_AVAILABLE:
                try:
                    return self._process_pdf_with_pdfplumber(file_path)
                except Exception as e:
                    logger.warning(f"⚠️ pdfplumber ناموفق: {e}")
            # تلاش با PyMuPDF
            if FITZ_AVAILABLE:
                try:
                    text_parts = []
                    doc = fitz.open(file_path)
                    for page_num in range(len(doc)):
                        page = doc[page_num]
                        words = page.get_text("words")
                        if words:
                            words.sort(key=lambda w: (round(w[3]), -w[0]))
                            line_text = " ".join(w[4] for w in words)
                        else:
                            line_text = page.get_text("text")
                        if line_text.strip():
                            text_parts.append(f"--- صفحه {page_num+1} ---\n{line_text}\n\n")
                    doc.close()
                    if text_parts:
                        full_text = '\n'.join(text_parts)
                        if self._is_text_good_quality(full_text):
                            logger.info(f"✅ PDF با PyMuPDF خوانده شد (کیفیت قابل قبول)")
                            return full_text, 'pdf'
                        else:
                            logger.warning("⚠️ کیفیت متن PyMuPDF پایین است")
                    else:
                        logger.warning("⚠️ PyMuPDF متنی استخراج نکرد")
                except Exception as e:
                    logger.warning(f"⚠️ PyMuPDF ناموفق: {e}")
            # تلاش با pypdf
            if PDF_AVAILABLE:
                try:
                    text_parts = []
                    with open(file_path, 'rb') as file:
                        reader = pypdf.PdfReader(file)
                        for page_num, page in enumerate(reader.pages, 1):
                            text = page.extract_text()
                            if text:
                                text_parts.append(f"--- صفحه {page_num} ---\n{text}")
                    if text_parts:
                        full_text = '\n'.join(text_parts)
                        if self._is_text_good_quality(full_text):
                            logger.info(f"✅ PDF با pypdf خوانده شد")
                            return full_text, 'pdf'
                        else:
                            logger.warning("⚠️ کیفیت متن pypdf پایین است")
                except Exception as e:
                    logger.warning(f"⚠️ pypdf ناموفق: {e}")
            # OCR به عنوان آخرین راه
            if OCR_AVAILABLE:
                try:
                    return self._ocr_pdf(file_path)
                except Exception as e:
                    logger.error(f"❌ OCR نیز ناموفق بود: {e}")
                    raise ValueError("تمام روش‌های استخراج متن PDF شکست خوردند")
            else:
                raise ImportError("هیچ روشی برای استخراج PDF در دسترس نیست (OCR نیز غیرفعال است)")
        
        elif suffix in ['.docx', '.doc']:
            if not DOCX_AVAILABLE:
                raise ImportError("python-docx نصب نیست")
            try:
                doc = Document(file_path)
                text_parts = []
                for para in doc.paragraphs:
                    if para.text.strip():
                        text_parts.append(para.text)
                return '\n'.join(text_parts), 'docx'
            except Exception as e:
                logger.error(f"خطا در خواندن DOCX: {e}")
                raise
        
        elif suffix == '.txt':
            encodings = ['utf-8', 'utf-8-sig', 'cp1256', 'windows-1256', 'iso-8859-1']
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        return f.read(), 'txt'
                except UnicodeDecodeError:
                    continue
            raise UnicodeDecodeError(f"نمی‌توان فایل را با encodingهای {encodings} خواند")
        
        else:
            raise ValueError(f"فرمت پشتیبانی نمی‌شود: {suffix}")

# ==================== ابزارهای کمکی ====================
def batch_preprocess(files: List[str], output_dir: str = "preprocessed", 
                    config: Dict[str, Any] = None) -> List[PreprocessedDocument]:
    processor = DocumentPreprocessor(config)
    results = []
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    for i, file_path in enumerate(files, 1):
        try:
            logger.info(f"🔧 پردازش فایل {i}/{len(files)}: {file_path}")
            doc = processor.preprocess_file(file_path)
            results.append(doc)
            output_file = output_path / f"{doc.document_id}.json"
            doc.save_to_file(str(output_file), 'json')
            logger.info(f"✅ فایل {i} پردازش و ذخیره شد: {output_file}")
        except Exception as e:
            logger.error(f"❌ خطا در پردازش {file_path}: {e}")
            continue
    return results

def test_preprocessor():
    print("🧪 تست پیش‌پردازشگر اسناد فارسی (بدون چانک‌بندی)")
    print("=" * 70)
    try:
        processor = DocumentPreprocessor()
        test_content = """
        قانون نمونه برای تست سیستم پیش‌پردازش
        
        فصل اول: کلیات
        
        ماده 1: این قانون به منظور تست سیستم پیش‌پردازش طراحی شده است.
        
        ماده 2: موارد زیر در این قانون تعریف می‌شوند:
        (الف) سیستم پردازش با Python 3.12 و FastAPI
        (ب) سند فارسی با فرمت PDF و DOCX
        (ج) ساختار قانونی با استاندارد ISO 9001:2015
        
        تبصره 1: تفسیر این قانون با مرجع ذیصلاح است.
        
        جدول 1: آمار نمونه
        سال | تعداد پرونده | مبلغ (میلیون ریال) | وضعیت
        1400 | ۱,۲۵۰ | ۴۵,۰۰۰ | فعال
        1401 | ۱,۴۲۰ | ۵۲,۰۰۰ | فعال
        1402 | ۱,۵۸۰ | ۶۱,۰۰۰ | غیرفعال
        
        ماده 3: سیستم باید از REST API و دیتابیس PostgreSQL استفاده کند.
        ایمیل پشتیبانی: support@company.com
        وبسایت: https://example.com/api/v1
        
        پایان قانون نمونه
        """
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', encoding='utf-8', delete=False) as f:
            f.write(test_content)
            temp_file = f.name
        print(f"📄 پردازش فایل تست: {temp_file}")
        doc = processor.preprocess_file(temp_file, "test_doc")
        print(f"✅ پیش‌پردازش موفقیت‌آمیز بود")
        print(f"📊 اطلاعات سند:")
        print(f"   شناسه سند: {doc.document_id}")
        print(f"   نوع فایل: {doc.file_type}")
        print(f"   اندازه متن اصلی: {len(doc.original_text)} کاراکتر")
        print(f"   اندازه متن نرمال‌شده: {len(doc.normalized_text)} کاراکتر")
        print(f"   تعداد جداول: {len(doc.tables)}")
        print(f"   تعداد مواد قانونی: {len(doc.legal_structure.articles) if doc.legal_structure else 0}")
        print(f"   زبان غالب: {doc.language_analysis.get('dominant_language', 'نامشخص')}")
        print(f"   کلمات انگلیسی: {doc.language_analysis.get('english_word_count', 0)}")
        if doc.technical_terms:
            total_terms = sum(len(v) for v in doc.technical_terms.values())
            print(f"   اصطلاحات فنی: {total_terms} مورد")
        doc.save_to_file("test_preprocessed.json", 'json')
        doc.save_to_file("test_preprocessed.txt", 'txt')
        print(f"\n📁 نتایج ذخیره شد: test_preprocessed.json, test_preprocessed.txt")
        print(f"\n🔍 نمونه متن نرمال‌شده (200 کاراکتر اول):")
        print(doc.normalized_text[:200])
        import os
        os.unlink(temp_file)
        print("\n" + "=" * 70)
        print("🎉 تست پیش‌پردازشگر کامل شد!")
    except Exception as e:
        print(f"❌ خطا در تست: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='پیش‌پردازشگر اسناد فارسی بدون چانک‌بندی')
    parser.add_argument('file_path', nargs='?', help='مسیر فایل ورودی')
    parser.add_argument('--output', '-o', default='preprocessed.json', help='مسیر خروجی')
    parser.add_argument('--format', '-f', choices=['json', 'txt'], default='json', help='فرمت خروجی')
    parser.add_argument('--test', action='store_true', help='اجرای تست سیستم')
    parser.add_argument('--batch', nargs='+', help='پردازش دسته‌ای فایل‌ها')
    parser.add_argument('--output_dir', default='preprocessed', help='پوشه خروجی برای پردازش دسته‌ای')
    args = parser.parse_args()
    if args.test:
        test_preprocessor()
    elif args.batch:
        print(f"🔧 شروع پردازش دسته‌ای {len(args.batch)} فایل")
        results = batch_preprocess(args.batch, args.output_dir)
        print(f"✅ پردازش دسته‌ای کامل شد: {len(results)} فایل پردازش شد")
    elif args.file_path:
        processor = DocumentPreprocessor()
        doc = processor.preprocess_file(args.file_path)
        doc.save_to_file(args.output, args.format)
        print(f"✅ پیش‌پردازش کامل شد. نتایج در {args.output} ذخیره شد.")
    else:
        parser.print_help()