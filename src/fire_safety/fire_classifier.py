# src/fire_safety/fire_classifier.py
"""
Fire safety document classifier for Persian documents.
"""

import re
import yaml
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class FireSafetyDocumentClassifier:
    """
    Classifier for firefighting documents based on keywords and patterns.
    """

    def __init__(self, config_path: str = None):
        """
        Initialize the classifier with an optional YAML configuration file.

        Args:
            config_path: Path to YAML configuration file. If None, default config is used.
        """
        if config_path:
            self.config = self._load_config(config_path)
        else:
            self.config = self._get_default_config()

        # ========== تغییر: اضافه کردن کلیدواژه‌های هفت دامنه ==========
        self.domain_keywords = self._get_domain_keywords()
        self.subcategory_keywords = self._get_subcategory_keywords()
        # ============================================================

        logger.info("✅ FireSafetyDocumentClassifier initialized.")

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from a YAML file."""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"❌ Error loading config: {e}")
            return self._get_default_config()

    def _get_default_config(self) -> Dict:
        """Return default configuration."""
        return {
            'operational_keywords': ['دستورالعمل', 'روش اجرا', 'مرحله', 'اقدام فوری'],
            'reference_keywords': ['جدول', 'مقادیر', 'شماره', 'کد'],
            'administrative_keywords': ['بخشنامه', 'دستور', 'ابلاغ', 'فرم']
        }

    # ========== تغییر: تعریف کلیدواژه‌های هفت دامنه ==========
    def _get_domain_keywords(self) -> Dict[str, List[str]]:
        """
        Return keywords for each of the 7 domains.
        """
        return {
            'public': [
                'آموزش', 'پیشگیری', 'شهروند', 'عمومی', 'بروشور', 'کپسول', 'تخلیه اضطراری',
                'شماره ۱۲۵', 'ایمنی خانه', 'خونسردی', 'فرار', 'هشدار عمومی', 'راهنمای شهروندی',
                'تماس با آتش‌نشانی', 'ایمنی خودرو', 'ایمنی محل کار', 'خاموش‌کننده دستی'
            ],
            'basic_training': [
                'انواع حریق', 'طبقه‌بندی آتش', 'کلاس آتش', 'خاموش‌کننده', 'کپسول CO2',
                'کپسول پودری', 'کف', 'اصول اطفای حریق', 'تجهیزات آتش‌نشانی', 'ایمنی صنعتی',
                'بازرسی ایمنی', 'مثلث آتش', 'اکسیژن', 'گرما', 'سوخت'
            ],
            'operational': [
                'دستورالعمل عملیات', 'تاکتیک', 'فرماندهی حادثه', 'نجات', 'امداد', 'مدیریت صحنه',
                'پروتکل واکنش', 'عملیات اطفاء', 'آتش‌نشان', 'حریق', 'حادثه', 'ایمنی عملیاتی'
            ],
            'standards': [
                'استاندارد', 'NFPA', 'ISO', 'مقررات ملی', 'مبحث حریق', 'ضوابط ایمنی',
                'دستورالعمل بازرسی', 'سیستم اعلام', 'سیستم اطفاء', 'کد', 'آیین‌نامه'
            ],
            'research': [
                'تحلیل حادثه', 'گزارش تحقیقاتی', 'مدل‌سازی آتش', 'فناوری جدید', 'مطالعه ایمنی',
                'شبیه‌سازی', 'پژوهش', 'حادثه بزرگ', 'آتش‌سوزی', 'رفتار آتش'
            ],
            'restricted': [
                'محرمانه', 'امنیتی', 'نقشه عملیاتی', 'زیرساخت حیاتی', 'اطلاعات امنیتی',
                'گزارش داخلی', 'سری', 'دسترسی محدود', 'محدود'
            ],
            'administrative': [
                'بخشنامه', 'ابلاغیه', 'مکاتبه', 'قرارداد', 'فرم', 'منابع انسانی', 'مالی',
                'بودجه', 'گزارش مدیریتی', 'دستور اداری', 'آیین‌نامه داخلی'
            ]
        }

    def _get_subcategory_keywords(self) -> Dict[str, Dict[str, List[str]]]:
        """
        Return subcategory keywords for each domain (optional).
        """
        # اینجا می‌توانید زیرشاخه‌های هر دامنه را تعریف کنید
        # برای سادگی، فعلاً یک دیکشنری خالی برمی‌گردانیم
        # در صورت نیاز بعداً تکمیل می‌شود
        return {}
    # ======================================================

    # ========== تغییر: متد جدید برای تشخیص دامنه ==========
    def classify_domain(self, text: str) -> str:
        """
        Determine the domain of the document based on keyword frequencies.
        Returns one of: 'public', 'basic_training', 'operational', 'standards',
                        'research', 'restricted', 'administrative'
        """
        text_lower = text.lower()
        scores = {domain: 0 for domain in self.domain_keywords}

        for domain, keywords in self.domain_keywords.items():
            for kw in keywords:
                if kw.lower() in text_lower:
                    scores[domain] += 1

        if max(scores.values()) == 0:
            logger.warning("⚠️ No domain keywords found. Defaulting to 'public'.")
            return 'public'

        best_domain = max(scores, key=scores.get)
        logger.info(f"📄 Detected domain: {best_domain}")
        return best_domain
    # ======================================================

    # ========== تغییر: به‌روزرسانی classify_document برای سازگاری ==========
    def classify_document(self, text: str) -> str:
        """
        Classify the document type based on keyword frequencies.
        (Maintained for backward compatibility; now returns domain)

        Returns:
            One of the 7 domains: 'public', 'basic_training', 'operational',
            'standards', 'research', 'restricted', 'administrative'
        """
        return self.classify_domain(text)
    # ======================================================================

    # ========== تغییر: متد جدید برای تشخیص زیرشاخه (اختیاری) ==========
    def classify_subcategory(self, domain: str, text: str) -> str:
        """
        Determine subcategory within the given domain.
        If no match, returns 'general'.
        """
        # فعلاً پیاده‌سازی ساده: همیشه 'general' برگردان
        # بعداً می‌توانید بر اساس self.subcategory_keywords پیاده‌سازی کنید
        return 'general'
    # =================================================================

    # ========== تغییر: متدهای جدید برای فراداده‌های اضافی ==========
    def determine_audience_access(self, domain: str, text: str = "") -> str:
        """
        Returns audience access level: 'citizen', 'expert', 'both', 'restricted'
        """
        mapping = {
            'public': 'citizen',
            'basic_training': 'both',
            'operational': 'expert',
            'standards': 'expert',
            'research': 'expert',
            'restricted': 'restricted',
            'administrative': 'expert'
        }
        return mapping.get(domain, 'expert')

    def determine_sensitivity(self, domain: str, priority: str,
                              has_warning: bool = False, has_hazard: bool = False) -> str:
        """
        Returns sensitivity: 'low', 'medium', 'high'
        """
        if priority == 'critical' or has_warning or has_hazard:
            return 'high'
        if priority == 'important':
            return 'medium'
        if domain in ('restricted', 'operational'):
            return 'medium'
        return 'low'

    def determine_response_style(self, audience_access: str) -> str:
        """
        Returns response style: 'simple' or 'technical'
        """
        return 'simple' if audience_access in ('citizen', 'both') else 'technical'
    # =================================================================

    # ====== متدهای زیر بدون تغییر باقی می‌مانند ======
    def detect_priority_level(self, text: str) -> str:
        """
        Detect the priority level of the document (critical, important, normal).

        Args:
            text: Document text.

        Returns:
            Priority level as string.
        """
        priority_keywords = {
            'critical': ['اضطراری', 'فوری', 'خطر', 'هشدار', 'آتش', 'انفجار'],
            'important': ['توجه', 'احتیاط', 'مهم', 'لازم'],
            'normal': []
        }

        text_lower = text.lower()
        for level, keywords in priority_keywords.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    logger.info(f"🎯 Priority level: {level}")
                    return level

        return 'normal'

    def extract_sections(self, text: str) -> List[Dict]:
        """
        Extract structural sections from the document (headers, numbered sections, tables, warnings).

        Args:
            text: Document text.

        Returns:
            List of section dictionaries with keys: type, content, start_pos, end_pos.
        """
        sections = []
        patterns = [
            (r'#+\s*(.+?)\n', 'header'),
            (r'(\d+\.\d*\.?\s+.+?)(?=\n\d+\.|\Z)', 'numbered_section'),
            (r'\|\s*.+?\s*\|', 'table'),
            (r'⚠️\s*(.+?)(?=\n\n|\Z)', 'warning'),
        ]

        for pattern, section_type in patterns:
            matches = re.finditer(pattern, text, re.DOTALL | re.MULTILINE)
            for match in matches:
                sections.append({
                    'type': section_type,
                    'content': match.group(),
                    'start_pos': match.start(),
                    'end_pos': match.end()
                })

        # If no sections found, treat the whole document as one section
        if not sections:
            sections.append({
                'type': 'full_document',
                'content': text,
                'start_pos': 0,
                'end_pos': len(text)
            })

        return sections