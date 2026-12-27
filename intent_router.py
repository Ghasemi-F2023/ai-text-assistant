import re
import unicodedata

PERSIAN_CHAR_MAP = {
    "ي": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "ؤ": "و", "إ": "ا", "أ": "ا"
}

def normalize_text(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    for k, v in PERSIAN_CHAR_MAP.items():
        t = t.replace(k, v)
    t = re.sub(r"\s+", " ", t).strip()
    return t

GREETING_PATTERNS = [
    r"^(سلام|درود|وقت بخیر|صبح بخیر|عصر بخیر|سلام علیکم|hello|hi)$",
    r"^\s*(سلام|درود|hello|hi)\s+(علیکم|خوبی|چطوری|چطورید|خوش آمدید|how are you)",
]

THANKS_PATTERNS = [
    r"^(ممنون|متشکرم|سپاس|تشکر|مرسی|thank|thanks)$",
    r"^\s*(ممنونم|تشکر میکنم|دمت گرم|دستت درد نکنه|thank you|thanks a lot)$",
]

SMALLTALK_PATTERNS = [
    r"^(چطوری|خوبی|حالت چطوره|چطورید|چه خبر|خوبید|how are you|how's it going)$",
    r"^\s*(خوبم|مرسی|دمت گرم|قربانت|فدات|i'm good|fine)$",
]

TECH_KEYWORDS = [
    # فارسی
    "nfpa", "مبحث", "اصول ایمنی", "کپسول", "اعلام حریق", "اطفاء",
    "فاز اول", "فاز دوم", "آتش", "حریق", "خاموش‌کننده", "پودر خشک",
    "co2", "شیلنگ", "هیدرانت", "اسپرینکلر", "رایزر", "عرض راه پله",
    "پله فرار", "خروج اضطراری", "دتکتور", "کپسول آتش‌نشانی",
    # انگلیسی
    "fire", "sprinkler", "hazard", "extinguisher", "suppression", "rescue",
    "emergency", "safety", "evacuation", "smoke", "detector", "alarm",
    "hydrant", "hose", "nozzle", "ppe", "scba", "standard", "operation",
    "nfpa", "iso", "ordinary hazard", "light hazard", "extra hazard"
]

# لیست جامع کلیدواژه‌های فارسی و انگلیسی برای تشخیص حوزه آتش‌نشانی
FIRE_SAFETY_KEYWORDS = [
    # فارسی
    'آتش', 'حریق', 'آتش‌نشانی', 'آتشنشانی', 'ایمنی', 'خاموش‌کننده', 'کپسول',
    'اطفاء', 'نجات', 'امداد', 'حادثه', 'انفجار', 'هشدار', 'خطر', 'پیشگیری',
    'تخلیه', 'اضطراری', 'شعله', 'دود', 'سنسور', 'اسپرینکلر', 'پله فرار',
    'شماره ۱۲۵', 'آتش‌سوزی', 'گاز', 'مونوکسید', 'کربن', 'NFPA', 'استاندارد',
    'دستورالعمل', 'عملیات', 'تجهیزات', 'PPE', 'تنفسی', 'آموزش', 'عمومی',
    'شهروند', 'بروشور', 'پرسش', 'راهنما', 'بحران', 'فرماندهی',
    # انگلیسی (کلیدواژه‌های اصلی و عبارات رایج)
    'fire', 'sprinkler', 'hazard', 'extinguisher', 'suppression', 'rescue',
    'emergency', 'safety', 'evacuation', 'smoke', 'detector', 'alarm',
    'hydrant', 'hose', 'nozzle', 'ppe', 'scba', 'nfpa', 'iso', 'standard',
    'operation', 'command', 'incident', 'first aid', 'hazmat', 'ordinary hazard',
    'light hazard', 'extra hazard', 'maximum distance', 'sprinklers',
    'firefighting', 'fire department', 'fire hose', 'fire blanket', 'fire alarm'
]

def detect_intent(query: str) -> str:
    q = normalize_text(query).lower()
    if not q or len(q) <= 2:
        return "empty"

    for pat in GREETING_PATTERNS:
        if re.search(pat, q):
            return "greeting"

    for pat in THANKS_PATTERNS:
        if re.search(pat, q):
            return "thanks"

    for pat in SMALLTALK_PATTERNS:
        if re.search(pat, q):
            return "smalltalk"

    words = q.split()
    if words and words[0] in ["سلام", "درود", "hello", "hi"] and len(words) < 5:
        return "greeting"

    if "?" in q or "؟" in q:
        return "question"

    if any(k in q for k in TECH_KEYWORDS):
        return "question"

    if len(words) > 3:
        return "question"

    return "question"

def is_fire_safety_related(query: str) -> bool:
    """
    بررسی می‌کند آیا سوال کاربر به حوزه آتش‌نشانی و ایمنی مرتبط است یا خیر.
    هم کلمات فارسی و هم انگلیسی پشتیبانی می‌شوند.
    """
    q = normalize_text(query).lower()
    if not q:
        return False
    for kw in FIRE_SAFETY_KEYWORDS:
        if kw in q:
            return True
    return False

def get_out_of_domain_response() -> dict:
    return {
        "answer": "سوال شما خارج از حوزه تخصصی این سامانه است. من به عنوان دستیار هوشمند اسناد آتش‌نشانی، فقط در زمینه‌های مرتبط با ایمنی، اطفای حریق، استانداردها و مدیریت بحران می‌توانم پاسخگو باشم. لطفاً سوال خود را در یکی از این حوزه‌ها مطرح کنید. در غیر این صورت، برای پیگیری موضوعات عمومی یا غیرمرتبط، به منابع دیگر مراجعه فرمایید.",
        "citations": [],
        "confidence": 100,
        "escalate": False,
        "intent": "out_of_domain"
    }

def get_greeting_response(role: str = "citizen") -> dict:
    if role == "expert":
        answer = "سلام. لطفاً موضوع فنی یا سند مرجع (صفحه/منبع) را مشخص کنید تا دقیق پاسخ بدهم."
    else:
        answer = "سلام! خوشحال می‌شوم کمک کنم. لطفاً سوال یا موضوع را بفرمایید."
    return {
        "answer": answer,
        "citations": [],
        "confidence": 100,
        "escalate": False,
        "intent": "greeting"
    }

def get_thanks_response(role: str = "citizen") -> dict:
    if role == "expert":
        answer = "خواهش می‌کنم. اگر سوال فنی دیگری دارید، در خدمتم."
    else:
        answer = "خواهش می‌کنم. همیشه آماده کمک به شما هستم."
    return {
        "answer": answer,
        "citations": [],
        "confidence": 100,
        "escalate": False,
        "intent": "thanks"
    }

def get_smalltalk_response(role: str = "citizen") -> dict:
    if role == "expert":
        answer = "سلام. در خدمت شما هستم. لطفاً سوال فنی خود را بپرسید."
    else:
        answer = "سلام! من خوبم، ممنون. چطور می‌توانم به شما کمک کنم؟"
    return {
        "answer": answer,
        "citations": [],
        "confidence": 100,
        "escalate": False,
        "intent": "smalltalk"
    }