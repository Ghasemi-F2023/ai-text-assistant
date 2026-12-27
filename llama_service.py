import logging
import json
from llama_cpp import Llama
from typing import List, Dict, Any, Optional

# تنظیمات لاگینگ
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class LocalLLMEngine:
    def __init__(self, model_path: str, n_ctx: int = 4096, n_gpu_layers: int = -1):
        """
        موتور تولید پاسخ مبتنی بر مدل محلی (Qwen2.5-7B-Instruct GGUF)
        """
        self.model_path = model_path
        try:
            logger.info(f"Loading LLM from: {model_path}")
            # تنظیمات بهینه برای Qwen و زبان فارسی
            self.llm = Llama(
                model_path=model_path,
                n_ctx=n_ctx,              # پنجره متنی (Context Window)
                n_gpu_layers=n_gpu_layers, # انتقال لایه‌ها به GPU
                verbose=False,             # کاهش نویز لاگ‌ها
                chat_format="chatml"       # فرمت استاندارد Qwen/Llama-3
            )
            logger.info("Local LLM loaded successfully.")
        except Exception as e:
            logger.critical(f"Failed to load Local LLM: {str(e)}")
            raise e

    def _construct_system_prompt(self, role: str) -> str:
        """
        ساخت پرامپت سیستمی بر اساس نقش کاربر
        """
        base_instruction = (
            "شما دستیار هوشمند سازمان آتش‌نشانی کاشان هستید. "
            "وظیفه شما پاسخگویی دقیق بر اساس 'اطلاعات زمینه' (Context) ارائه شده است. "
            "هرگز از دانش قبلی خود که در Context نیست استفاده نکنید. "
            "اگر پاسخ در Context نبود، صراحتاً بگویید نمی‌دانید."
        )

        if role == "citizen":
            # پرامپت شهروند: همدلانه، ساده، کوتاه
            return (
                f"{base_instruction}\n"
                "مخاطب: یک شهروند عادی (غیر متخصص).\n"
                "لحن: آرام‌بخش، محترمانه، ساده و بدون اصطلاحات پیچیده.\n"
                "الزامات:\n"
                "1. اگر سوال در مورد حادثه جاری است، فوراً به تماس با 125 تاکید کن.\n"
                "2. پاسخ‌ها کوتاه و کاربردی باشد.\n"
                "3. خروجی باید حتماً فرمت JSON باشد."
            )
        elif role == "expert":
            # پرامپت کارشناس: فنی، دقیق، با استناد
            return (
                f"{base_instruction}\n"
                "مخاطب: افسر ایمنی یا کارشناس آتش‌نشانی.\n"
                "لحن: رسمی، فنی، دقیق و ساختاریافته.\n"
                "الزامات:\n"
                "1. به شماره ماده، تبصره یا نام استاندارد (مثلاً NFPA) موجود در متن اشاره کن.\n"
                "2. جزئیات فنی (اعداد، ابعاد، الزامات) را دقیق ذکر کن.\n"
                "3. خروجی باید حتماً فرمت JSON باشد."
            )
        else:
            return base_instruction

    def generate_response(
        self, 
        query: str, 
        context_chunks: List[Dict[str, Any]], 
        role: str = "citizen",
        table_format: bool = False
    ) -> Dict[str, Any]:
        """
        تولید پاسخ نهایی به صورت JSON ساختاریافته
        """
        system_prompt = self._construct_system_prompt(role)
        
        # تنظیم پرامپت بر اساس نوع درخواست (جدول یا توضیح)
        if table_format:
            system_prompt += (
                " اطلاعات زیر به صورت جدول است. لطفاً پاسخ را دقیقاً در همان قالب جدول (با خطوط عمودی | و خطوط جداکننده ---) بنویس. "
                "از نوشتن توضیحات اضافی خودداری کن و فقط جدول را برگردان."
            )
        else:
            system_prompt += (
                " اگر اطلاعات به صورت جدول است، می‌توانی از آن برای پاسخ به سوال استفاده کنی، "
                "اما پاسخ را به صورت متن روان و توضیحی بنویس. از آوردن جدول در پاسخ خودداری کن."
            )
        
        # آماده‌سازی متن Context برای تزریق به پرامپت
        formatted_context = ""
        for idx, chunk in enumerate(context_chunks):
            source_info = f"(منبع: {chunk.get('source', 'Unknown')} - ص {chunk.get('page', '?')})"
            formatted_context += f"--- بخش {idx+1} {source_info} ---\n{chunk['text']}\n\n"

        # پیام کاربر نهایی بر اساس نوع درخواست
        if table_format:
            user_message = (
                f"اطلاعات زمینه (Context) که به صورت جدول است:\n{formatted_context}\n\n"
                f"سوال کاربر: {query}\n\n"
                "پاسخ را دقیقاً در قالب JSON زیر تولید کن:\n"
                "{\n"
                '  "answer": "اینجا فقط جدول را با فرمت مارک‌دان (خطوط | و ---) بنویس. هیچ متن اضافی دیگری ننویس.",\n'
                '  "confidence": عدد بین 0 تا 100,\n'
                '  "sources": ["لیست منابع استفاده شده"],\n'
                '  "escalate": true/false\n'
                "}"
            )
        else:
            user_message = (
                f"اطلاعات زمینه (Context):\n{formatted_context}\n\n"
                f"سوال کاربر: {query}\n\n"
                "پاسخ را دقیقاً در قالب JSON زیر تولید کن:\n"
                "{\n"
                '  "answer": "متن پاسخ نهایی شما (به صورت روان و توضیحی)",\n'
                '  "confidence": عدد بین 0 تا 100,\n'
                '  "sources": ["لیست منابع استفاده شده"],\n'
                '  "escalate": true/false\n'
                "}"
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]

        try:
            # فراخوانی مدل با اجبار به فرمت JSON
            response = self.llm.create_chat_completion(
                messages=messages,
                temperature=0.1,       # دمای پایین برای کاهش توهم
                max_tokens=2048,        # افزایش برای جدول‌های بزرگتر
                response_format={"type": "json_object"} # اجبار به تولید JSON معتبر
            )
            
            raw_content = response['choices'][0]['message']['content']
            
            # تلاش برای پارس کردن JSON
            try:
                parsed_json = json.loads(raw_content)
                return parsed_json
            except json.JSONDecodeError:
                logger.warning("Model failed to generate valid JSON. Returning raw text.")
                return {
                    "answer": raw_content,
                    "confidence": 50,
                    "sources": [],
                    "escalate": True
                }

        except Exception as e:
            logger.error(f"Error in LLM generation: {e}")
            return {
                "answer": "متاسفانه خطایی در پردازش رخ داد. لطفاً دوباره تلاش کنید.",
                "confidence": 0,
                "sources": [],
                "escalate": True
            }

    def generate_general(
        self,
        query: str,
        temperature: float = 0.7,
        max_tokens: int = 512
    ) -> str:
        """
        تولید پاسخ عمومی (بدون context) با دمای بالاتر
        """
        messages = [
            {"role": "system", "content": "شما یک دستیار هوشمند و دوستانه هستید که به سوالات عمومی پاسخ می‌دهید."},
            {"role": "user", "content": query}
        ]
        try:
            response = self.llm.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response['choices'][0]['message']['content']
        except Exception as e:
            logger.error(f"Error in general generation: {e}")
            return "متاسفانه در پردازش سوال شما خطایی رخ داد."

# --- بخش تست ماژول ---
if __name__ == "__main__":
    MODEL_PATH = "models/qwen2-7b-instruct-q5_k_m.gguf"
    
    try:
        engine = LocalLLMEngine(model_path=MODEL_PATH, n_gpu_layers=33)
        
        fake_chunks = [
            {"text": "طبق مبحث سوم مقررات ملی ساختمان، حداقل عرض راه پله فرار ۱۱۰ سانتی‌متر است.", "source": "Mabhas 3", "page": 45},
            {"text": "در ساختمان‌های مسکونی بالای ۴ طبقه نصب سیستم اعلام حریق الزامی است.", "source": "Mabhas 3", "page": 50}
        ]
        
        print("\n--- تست کارشناس ---")
        expert_res = engine.generate_response("عرض راه پله فرار چقدر باید باشد؟", fake_chunks, role="expert")
        print(json.dumps(expert_res, ensure_ascii=False, indent=2))
        
        print("\n--- تست شهروند ---")
        citizen_res = engine.generate_response("پله‌های اضطراری باید چقدر پهن باشن؟", fake_chunks, role="citizen")
        print(json.dumps(citizen_res, ensure_ascii=False, indent=2))
        
        print("\n--- تست عمومی ---")
        general_res = engine.generate_general("قیمت طلا چند است؟", temperature=0.7)
        print(general_res)
        
    except Exception as e:
        print(f"Test skipped or failed: {e}")