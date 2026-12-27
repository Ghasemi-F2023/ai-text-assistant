"""
Hybrid RAG module with hybrid search capability (Dense + Sparse) using Qdrant's native sparse vectors.
Final version with specialized firefighting query expansion and ready for integration with PDF Parser.
"""

import logging
import uuid
import re
import os
from typing import List, Dict, Any, Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, SparseVectorParams, SparseIndexParams
from FlagEmbedding import BGEM3FlagModel, FlagReranker

# Attempt to import huggingface_hub (for automatic model download)
try:
    from huggingface_hub import snapshot_download
    HUB_AVAILABLE = True
except ImportError:
    HUB_AVAILABLE = False
    logging.warning("huggingface_hub is not installed. To automatically download models, install it: pip install huggingface_hub")

# Logger setup
logger = logging.getLogger(__name__)


###########################################################################
# Specialized Firefighting Query Expander
###########################################################################
class QueryExpander:
    """
    Query expansion class using a dictionary of firefighting-specific synonyms.
    """

    def __init__(self):
        # Specialized firefighting synonym dictionary (extendable)
        self.synonyms = {
            # ========== Fire types and classes ==========
            "حریق": ["آتش", "آتش‌سوزی", "fire", "آتش گرفتن", "شعله", "آتش زدن"],
            "آتش": ["حریق", "آتش‌سوزی", "fire", "شعله", "آتش گرفتن"],
            "آتش سوزی": ["حریق", "آتش", "fire", "حادثه آتش"],
            "کلاس آتش": ["کلاس حریق", "fire class", "طبقه‌بندی آتش"],

            # Fire classes
            "کلاس A": ["حریق مواد جامد", "چوب", "کاغذ", "پارچه", "پلاستیک", "مواد جامد قابل اشتعال"],
            "کلاس B": ["حریق مایعات قابل اشتعال", "بنزین", "نفت", "الکل", "رنگ روغنی", "مایعات قابل اشتعال"],
            "کلاس C": ["حریق گازها", "گاز شهری", "متان", "پروپان", "بوتان", "گاز قابل اشتعال"],
            "کلاس D": ["حریق فلزات", "سدیم", "پتاسیم", "منیزیم", "آلومینیوم", "فلزات قابل اشتعال"],
            "کلاس E": ["حریق الکتریکی", "تجهیزات برقی", "تابلو برق", "کابل برق", "حریق برقی"],
            "کلاس F": ["حریق روغن و چربی", "روغن خوراکی", "چربی پخت و پز", "آشپزخانه صنعتی"],

            # ========== Personal Protective Equipment (PPE) ==========
            "تجهیزات حفاظت فردی": ["PPE", "وسایل حفاظتی", "پوشاک آتشنشان", "لوازم ایمنی"],
            "کلاه ایمنی": ["helmet", "کلاه آتشنشانی", "محافظ سر"],
            "لباس عملیاتی": ["turnout gear", "bunker gear", "اورکت آتشنشانی", "لباس ضد حریق", "لباس مقاوم در برابر حریق"],
            "دستکش": ["gloves", "دستکش ایمنی", "دستکش ضد حریق"],
            "چکمه": ["boots", "چکمه ایمنی", "پوتین آتشنشانی", "چکمه با پنجه فولادی"],
            "مقنعه ضد حریق": ["hood", "flash hood", "پوشش سر و گردن", "مقنعه مقاوم در برابر حریق"],

            # ========== Breathing apparatus ==========
            "دستگاه تنفسی": ["SCBA", "Self-Contained Breathing Apparatus", "سیلندر هوا", "ماسک تنفسی", "دستگاه تنفسی هوای فشرده"],
            "سیلندر هوا": ["کپسول هوا", "سیلندر هوای فشرده", "کپسول تنفسی"],
            "ماسک": ["ماسک صورت", "ماسک تنفسی", "face mask"],
            "تنفس": ["نفس کشیدن", "respiratory", "اکسیژن"],

            # ========== Firefighting tools and equipment ==========
            "خاموش کننده": ["کپسول آتشنشانی", "اطفاء کننده", "extinguisher", "کپسول اطفاء حریق"],
            "کپسول": ["خاموش کننده", "کپسول آتشنشانی", "سیلندر"],
            "پودر خشک": ["dry powder", "پودر شیمیایی خشک", "پودر اطفاء"],
            "دی اکسید کربن": ["CO2", "کربن دی اکسید", "گاز کربنیک", "انیدرید کربنیک"],
            "کف": ["foam", "فوم", "کف آتشنشانی", "کف اطفاء"],
            "کف پرتوسعه": ["high expansion foam", "کف با انبساط بالا"],
            "AFFF": ["کف تشکیل‌دهنده لایه آبی", "آب‌کف", "کف مخصوص هیدروکربن‌ها"],
            "شیلنگ": ["hose", "لوله آتشنشانی", "لوله خرطومی"],
            "شیلنگ لاستیکی": ["hose reel", "هوزریل", "شیلنگ نیمه سخت"],
            "شیلنگ نواری": ["lay flat", "شیلنگ تخت", "شیلنگ کنفی"],
            "سرلوله": ["nozzle", "نازل", "سر شیلنگ", "لوله مه‌پاش"],
            "لوله مه‌پاش": ["fog nozzle", "نازل مه‌پاش", "سرلوله ایجاد مه"],
            "پمپ": ["fire pump", "پمپ آتشنشانی", "تلمبه"],
            "هیدرانت": ["hydrant", "شیر آتشنشانی", "انشعاب آب آتشنشانی", "شیر هیدرانت"],
            "جعبه آتشنشانی": ["fire box", "جعبه هوزریل", "کابینت آتشنشانی", "جعبه لوله آب آتشنشانی"],

            # ========== Rescue equipment ==========
            "ست هیدرولیک نجات": ["hydraulic rescue tools", "Jaws of Life", "فک زندگی", "قیچی هیدرولیک", "بازکننده هیدرولیک"],
            "فک زندگی": ["Jaws of Life", "قیچی هیدرولیک", "ابزار نجات"],
            "قیچی": ["قیچی برش", "cutter", "برش"],
            "نردبان": ["ladder", "نردبان آتشنشانی", "نردبان هیدرولیکی", "بالابر"],
            "نردبان هیدرولیکی": ["aerial ladder", "turntable ladder", "نردبان بلند"],
            "طناب نجات": ["rope", "طناب", "طناب ایمنی", "طناب نجات در ارتفاع"],

            # ========== Detection equipment ==========
            "دوربین حرارتی": ["thermal imaging camera", "TIC", "دوربین تصویربرداری حرارتی", "ترموویژن"],
            "دتکتور": ["detector", "کاشف", "حسگر"],
            "دتکتور دود": ["smoke detector", "کاشف دود", "حسگر دود"],
            "دتکتور حرارتی": ["heat detector", "کاشف حرارت", "حسگر حرارتی"],
            "دتکتور شعله": ["flame detector", "کاشف شعله", "حسگر شعله"],
            "اعلام حریق": ["fire alarm", "آژیر", "سیستم اعلام خطر", "آژیر آتشنشانی"],

            # ========== Technical concepts and standards ==========
            "اسپرینکلر": ["sprinkler", "آبپاش خودکار", "سیستم بارنده", "سر آبپاش"],
            "سیستم بارنده خودکار": ["automatic sprinkler system", "اسپرینکلر اتوماتیک"],
            "رایزر": ["standpipe", "لوله ایستاده", "لوله عمودی آتشنشانی"],
            "رایزر خشک": ["dry riser", "لوله ایستاده خشک", "سیستم لوله خشک"],
            "رایزر تر": ["wet riser", "لوله ایستاده تر", "سیستم لوله تر"],
            "لوله ایستاده": ["standpipe", "رایزر", "استندپایپ"],

            # Fire suppression systems
            "سیستم لوله تر": ["wet pipe system", "سیستم مرطوب", "لوله‌های پر از آب"],
            "سیستم لوله خشک": ["dry pipe system", "لوله‌های خالی از آب", "مناطق سردسیر"],
            "سیستم پیش‌عملگر": ["pre-action system", "سیستم پیش‌فعال", "مناسب اتاق سرور"],
            "سیستم سیلابی": ["deluge system", "سیستم دلوژ", "تخلیه حجم زیاد آب"],

            # Fire resistance
            "مقاوم در برابر حریق": ["fire resistant", "ضد حریق", "مقاوم در برابر آتش"],
            "درب مقاوم در برابر حریق": ["fire door", "درب ضد حریق", "درب حریق‌بند"],
            "دیوار مقاوم در برابر حریق": ["fire resistant wall", "دیوار ضد حریق", "دیوار حریق‌بند"],
            "دریچه مقاوم در برابر حریق": ["fire damper", "دمپر ضد حریق", "دریچه ضد حریق"],
            "پوشش ضد حریق": ["intumescent coating", "پوشش متورم‌شونده", "رنگ ضد حریق"],
            "درجه مقاومت در برابر حریق": ["fire-resistance rating", "مدت زمان مقاومت", "رتبه مقاومت"],

            # ========== Operational terms ==========
            "فرمانده حادثه": ["incident commander", "IC", "فرمانده عملیات", "مدیر حادثه"],
            "پست فرماندهی": ["command post", "CP", "مرکز کنترل", "ستاد فرماندهی"],
            "افسر ایمنی": ["safety officer", "مسئول ایمنی", "ناظر ایمنی"],
            "حمله به حریق": ["attack", "عملیات اطفاء", "حمله تهاجمی", "حمله تدافعی"],
            "تهویه": ["ventilation", "تخلیه دود", "تهویه حریق"],
            "لوله کشی": ["charging a hose", "تحت فشار قرار دادن شیلنگ", "آماده‌سازی شیلنگ"],
            "باز": ["بازشو", "دهانه", "opening"],
            "بازشو": ["opening", "دریچه", "منفذ"],
            "پله فرار": ["fire escape", "راه پله اضطراری", "پلکان فرار"],
            "خروج اضطراری": ["emergency exit", "راه خروج", "مسیر فرار"],
            "مسیر فرار": ["means of egress", "راه خروج اضطراری", "مسیر تخلیه"],

            # ========== Hazardous materials and chemicals ==========
            "مواد شیمیایی": ["chemicals", "مواد خطرناک", "مواد شیمیایی خطرناک"],
            "گاز": ["gas", "گاز قابل اشتعال", "گاز سمی"],
            "گاز قابل اشتعال": ["combustible gas", "گاز آتش‌گیر", "گاز قابل احتراق"],
            "مایع قابل اشتعال": ["flammable liquid", "مایع آتش‌گیر", "مایع قابل احتراق"],
            "خطر": ["hazard", "خطرناک", "حادثه", "ریسک"],
            "انفجار": ["explosion", "blast", "ترکیدن"],
            "مواد سمی": ["toxic materials", "سمی", "زهرآگین"],
            "مواد خورنده": ["corrosive materials", "خورندگی", "خورنده"],

            # ========== Common codes and abbreviations ==========
            "MAT": ["ماده", "کد ماده", "material", "مواد"],
            "CHEM": ["شیمیایی", "مواد شیمیایی", "chemical"],
            "HDPE": ["پلی‌اتیلن با چگالی بالا", "high density polyethylene", "پلی‌اتیلن"],
            "PP": ["پلی‌پروپیلن", "polypropylene", "پلی‌پروپیلن"],
            "PVC": ["پلی وینیل کلراید", "polyvinyl chloride", "پی وی سی"],
            "ABS": ["اکریلونیتریل بوتادین استایرن", "acrylonitrile butadiene styrene"],
            "CO2": ["دی اکسید کربن", "کربن دی اکسید", "گاز کربنیک"],
            "AFFF": ["کف تشکیل‌دهنده لایه آبی", "aqueous film forming foam", "کف مخصوص هیدروکربن‌ها"],
            "SCBA": ["دستگاه تنفسی", "self-contained breathing apparatus", "سیلندر هوا"],
            "PPE": ["تجهیزات حفاظت فردی", "personal protective equipment", "وسایل ایمنی"],
            "NFPA": ["انجمن ملی حفاظت از حریق", "National Fire Protection Association", "استاندارد NFPA"],

            # ========== Numbers and quantities ==========
            "درجه حرارت": ["دما", "temperature", "حرارت"],
            "دمای اشتعال": ["flash point", "نقطه اشتعال", "دمای آتش‌گیری"],
            "دمای خوداشتعالی": ["autoignition temperature", "دمای خودآتش‌گیری"],
            "غلظت": ["concentration", "تراکم", "چگالی"],
            "فشار": ["pressure", "فشار سیال", "bar", "psi"],
        }

        # Stop words (words that should not be expanded)
        self.stopwords = {"و", "یا", "در", "به", "با", "از", "برای", "این", "آن", "یک", "چند"}

    def expand_query(self, query: str, max_length: int = 200) -> str:
        """
        Expand query by adding synonyms.
        """
        # Tokenize the original query into words
        words = re.findall(r'[\w\u0600-\u06FF]+', query)

        # Set of additional words
        expansions = []

        # For each word in the query
        for word in words:
            if word in self.synonyms and word not in self.stopwords:
                expansions.extend(self.synonyms[word])

        # Remove duplicates
        expansions = list(set(expansions))

        # Build the final expanded query
        if expansions:
            expanded_query = query + " " + " ".join(expansions)
        else:
            expanded_query = query

        # Optionally limit length
        if len(expanded_query) > max_length:
            expanded_query = expanded_query[:max_length]

        return expanded_query

    def expand_query_advanced(self, query: str) -> str:
        """
        Advanced version that also considers multi-word phrases.
        """
        # Replace key phrases directly
        expansions = []

        # Check for key phrases
        key_phrases = [
            "فولاد ضد زنگ",
            "مقاوم در برابر خوردگی",
            "اسید سولفوریک",
            "پلی‌اتیلن",
            "پلی‌پروپیلن",
            "دمای اشتعال",
            "محلول شیمیایی",
            "کلاس آتش",
            "تجهیزات حفاظت فردی",
            "دستگاه تنفسی",
            "ست هیدرولیک نجات",
            "فک زندگی",
            "دوربین حرارتی",
            "سیستم بارنده خودکار",
            "رایزر خشک",
            "رایزر تر",
            "مقاوم در برابر حریق",
            "فرمانده حادثه",
            "پست فرماندهی",
            "مواد شیمیایی خطرناک"
        ]

        for phrase in key_phrases:
            if phrase in query and phrase in self.synonyms:
                expansions.extend(self.synonyms[phrase])

        if expansions:
            expanded = query + " " + " ".join(list(set(expansions)))
        else:
            expanded = self.expand_query(query)

        return expanded


###########################################################################
# Main Hybrid RAG Class
###########################################################################
class HybridRAG:
    """
    RAG class with hybrid search (Dense + Sparse) by storing sparse vectors directly in Qdrant.
    Supports Qdrant's internal fusion (RRF/DBSF) and re-ranking with a reranker.
    """

    def __init__(
        self,
        collection_name: str = "fire_department_docs",
        dense_vector_size: int = 1024,               # bge-m3 dense dimension
        host: str = "localhost",
        port: int = 6333,
        dense_model_path: str = "./bge-m3-model",    # Local path for bge-m3 model
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        use_fp16: bool = True,
        recreate_collection: bool = False,
        encode_batch_size: int = 32,                 # Batch size for embedding
        auto_download: bool = True                    # Automatically download if model missing
    ):
        self.collection_name = collection_name
        self.dense_vector_size = dense_vector_size
        self.use_fp16 = use_fp16
        self.encode_batch_size = encode_batch_size

        # Connect to Qdrant
        self.client = QdrantClient(host=host, port=port)
        logger.info(f"✅ Connected to Qdrant at {host}:{port}")

        # ========== Automatic download of dense model ==========
        self.dense_model_path = dense_model_path
        if auto_download and not os.path.exists(self.dense_model_path):
            if HUB_AVAILABLE:
                logger.info(f"📥 Model not found at {self.dense_model_path}. Downloading from HuggingFace...")
                try:
                    # Download BAAI/bge-m3 to the specified path
                    snapshot_download(
                        repo_id="BAAI/bge-m3",
                        local_dir=self.dense_model_path,
                        local_dir_use_symlinks=False,
                        ignore_patterns=["*.safetensors", "*.bin"]  # Adjust patterns if needed
                    )
                    logger.info(f"✅ Model successfully saved to {self.dense_model_path}.")
                except Exception as e:
                    logger.error(f"❌ Error downloading model: {e}")
                    raise
            else:
                raise FileNotFoundError(
                    f"Model not found at {self.dense_model_path} and huggingface_hub is not available for auto-download. "
                    "Please download the model manually or install huggingface_hub."
                )

        # ========== Dense/Sparse model (bge-m3) ==========
        try:
            self.encoder = BGEM3FlagModel(
                self.dense_model_path,
                use_fp16=use_fp16,
                device='cpu'
            )
            logger.info(f"✅ Loaded BGEM3FlagModel from {self.dense_model_path}")
        except Exception as e:
            logger.error(f"❌ Failed to load encoder: {e}")
            raise

        # ========== Reranker model ==========
        # FlagReranker automatically downloads from HuggingFace if not local
        try:
            self.reranker = FlagReranker(
                reranker_model,
                use_fp16=use_fp16
            )
            logger.info(f"✅ Loaded reranker: {reranker_model}")
        except Exception as e:
            logger.error(f"❌ Failed to load reranker: {e}")
            raise

        # ========== Query Expander ==========
        self.expander = QueryExpander()
        logger.info("✅ QueryExpander initialized")

        # Create collection with sparse vector support
        self._init_collection(recreate_collection)

    def _init_collection(self, recreate: bool):
        """Create or reset the collection with sparse vector support."""
        collections = self.client.get_collections().collections
        existing_names = [c.name for c in collections]

        if self.collection_name in existing_names:
            if recreate:
                logger.warning(f"⚠️ Collection '{self.collection_name}' exists. Deleting...")
                self.client.delete_collection(self.collection_name)
                self._create_collection()
            else:
                logger.info(f"📁 Using existing collection: {self.collection_name}")
        else:
            self._create_collection()

    def _create_collection(self):
        """Create a collection with two vector types: dense (default) and sparse (named 'sparse')."""
        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.dense_vector_size,
                    distance=Distance.COSINE
                ),
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(on_disk=True)   # Store on disk to reduce RAM usage
                    )
                }
            )
            logger.info(f"✅ Collection '{self.collection_name}' created successfully with sparse support.")
        except Exception as e:
            logger.error(f"❌ Failed to create collection: {e}")
            raise

    def _normalize_persian_text(self, text: str) -> str:
        """
        Basic normalization of Persian text for search:
        - Convert Arabic Yeh to Persian Yeh
        - Convert Arabic Kaf to Persian Kaf
        - Convert Persian/Arabic digits to English digits
        """
        if not text:
            return text

        # Map Arabic characters to Persian
        arabic_to_persian = {
            'ي': 'ی',   # Arabic Yeh to Persian Yeh
            'ى': 'ی',   # Another form of Arabic Yeh
            'ك': 'ک',   # Arabic Kaf to Persian Kaf
            'ؤ': 'و',
            'ئ': 'ی',
            'أ': 'ا',
            'إ': 'ا',
            'ة': 'ه',
            'ۀ': 'ه',
        }
        for ar, fa in arabic_to_persian.items():
            text = text.replace(ar, fa)

        # Convert Persian/Arabic digits to English digits
        persian_digits = str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩', '01234567890123456789')
        text = text.translate(persian_digits)

        return text

    def encode_texts(self, texts: List[str]) -> tuple:
        """
        Generate both dense and sparse vectors for a list of texts.
        ⭐ Improved: using batch_size and normalizing dense vectors.
        """
        if not texts:
            return np.array([]), []
        output = self.encoder.encode(
            texts,
            batch_size=self.encode_batch_size,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False
        )
        dense_vecs = output['dense_vecs']
        # Normalize dense vectors for optimal cosine search
        dense_norms = np.linalg.norm(dense_vecs, axis=1, keepdims=True)
        dense_norms = np.where(dense_norms == 0, 1, dense_norms)
        dense_vecs = dense_vecs / dense_norms
        sparse_vecs = output['lexical_weights']
        return dense_vecs, sparse_vecs

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
        batch_size: int = 100
    ) -> List[str]:
        """
        Add documents to Qdrant:
        - Generate dense and sparse vectors
        - Store with unique ID (UUID if not provided)
        """
        if not texts:
            logger.warning("⚠️ No texts provided.")
            return []

        logger.info(f"🔍 Encoding {len(texts)} texts...")
        dense_vecs, sparse_vecs = self.encode_texts(texts)

        points = []
        added_ids = []
        for i, (text, dense_vec, sparse_dict) in enumerate(zip(texts, dense_vecs, sparse_vecs)):
            point_id = ids[i] if ids and i < len(ids) else str(uuid.uuid4())

            payload = {"text": text}
            if metadatas and i < len(metadatas):
                payload.update(metadatas[i])

            sparse_vector = models.SparseVector(
                indices=list(sparse_dict.keys()),
                values=list(sparse_dict.values())
            )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "": dense_vec.tolist(),
                        "sparse": sparse_vector
                    },
                    payload=payload
                )
            )
            added_ids.append(point_id)

        total = len(points)
        for i in range(0, total, batch_size):
            batch = points[i:i+batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
            logger.info(f"📤 Uploaded batch {i//batch_size + 1}/{(total-1)//batch_size + 1} to Qdrant")

        logger.info(f"✅ Added {total} documents to collection.")
        return added_ids

    def hybrid_search(
        self,
        query: str,
        top_k_initial: int = 50,
        top_k_final: int = 5,
        fusion_algorithm: models.Fusion = models.Fusion.DBSF,
        use_reranker: bool = True,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search with two separate queries:
        - dense vector from the original query
        - sparse vector from the expanded query
        """
        # Normalize original query
        original_query = self._normalize_persian_text(query)

        # Generate expanded query and normalize it
        expanded_query = self.expander.expand_query_advanced(original_query)
        expanded_query = self._normalize_persian_text(expanded_query)

        # ========== Generate dense vector from original query ==========
        dense_vec, _ = self.encode_texts([original_query])
        dense_vec = dense_vec[0]
        dense_norm = np.linalg.norm(dense_vec)
        if dense_norm > 0:
            dense_vec = dense_vec / dense_norm

        # ========== Generate sparse vector from expanded query ==========
        _, sparse_dict = self.encode_texts([expanded_query])
        sparse_vec = models.SparseVector(
            indices=list(sparse_dict[0].keys()),
            values=list(sparse_dict[0].values())
        )

        # Build Qdrant filter if provided
        q_filter = None
        if filter_conditions:
            must_conditions = []
            for key, value in filter_conditions.items():
                must_conditions.append(models.FieldCondition(
                    key=key,
                    match=models.MatchValue(value=value)
                ))
            q_filter = models.Filter(must=must_conditions)

        # Hybrid request with two prefetches
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec.tolist(),
                    using="",
                    limit=top_k_initial
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    limit=top_k_initial
                )
            ],
            query=models.FusionQuery(
                fusion=fusion_algorithm
            ),
            limit=top_k_initial * 2,
            with_payload=True,
            with_vectors=False,
            query_filter=q_filter
        ).points

        # Convert results to list of dictionaries
        candidates = []
        for hit in search_result:
            candidates.append({
                "id": hit.id,
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                "metadata": {k: v for k, v in hit.payload.items() if k != "text"}
            })

        # Reranking step using original query
        if use_reranker and candidates:
            logger.info(f"🔄 Reranking {len(candidates)} results...")
            pairs = [[original_query, doc["text"]] for doc in candidates]
            rerank_scores = self.reranker.compute_score(pairs, normalize=False)

            for i, doc in enumerate(candidates):
                doc["rerank_score"] = rerank_scores[i]

            candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        # Final selection and deduplication
        final_results = []
        seen_ids = set()
        for doc in candidates:
            if doc["id"] not in seen_ids:
                seen_ids.add(doc["id"])
                final_results.append(doc)
                if len(final_results) >= top_k_final:
                    break

        logger.info(f"🔎 Query '{original_query[:50]}...' (expanded: '{expanded_query[:30]}...') returned {len(final_results)} results.")
        return final_results

    def dense_search_only(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Dense search only (for comparison)."""
        query = self._normalize_persian_text(query)
        dense_vec, _ = self.encode_texts([query])
        dense_vec = dense_vec[0]

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vec.tolist(),
            using="",
            limit=top_k,
            with_payload=True
        )
        results = response.points
        formatted = []
        for hit in results:
            formatted.append({
                "id": hit.id,
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                "metadata": {k: v for k, v in hit.payload.items() if k != "text"}
            })
        return formatted

    def sparse_search_only(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Sparse search only (for comparison)."""
        query = self._normalize_persian_text(query)
        _, sparse_dict = self.encode_texts([query])
        sparse_vec = models.SparseVector(
            indices=list(sparse_dict[0].keys()),
            values=list(sparse_dict[0].values())
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=sparse_vec,
            using="sparse",
            limit=top_k,
            with_payload=True
        )
        results = response.points
        formatted = []
        for hit in results:
            formatted.append({
                "id": hit.id,
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                "metadata": {k: v for k, v in hit.payload.items() if k != "text"}
            })
        return formatted

    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "points_count": info.points_count,
                "vectors_count": info.vectors_count,
                "status": info.status,
                "dense_vector_size": self.dense_vector_size,
                "sparse_support": True
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {"error": str(e)}

    def close(self):
        """Close the connection."""
        try:
            self.client.close()
            logger.info("🔒 Qdrant client closed.")
        except Exception as e:
            if logger:
                logger.error(f"Error closing client: {e}")

    def __del__(self):
        try:
            self.close()
        except:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


###########################################################################
# Usage example (with Query Expansion and ready for PDF Parser)
###########################################################################
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    hybrid = HybridRAG(
        collection_name="fire_department_test",
        dense_model_path="./bge-m3-model",
        reranker_model="BAAI/bge-reranker-v2-m3",
        use_fp16=True,
        recreate_collection=True
    )

    texts = [
        "MAT-101: ماده اولیه پلی‌اتیلن با چگالی بالا (HDPE) برای تولید لوله‌های صنعتی",
        "MAT-202: فولاد ضد زنگ 316L مناسب برای محیط‌های خورنده",
        "مواد شیمیایی - اسید سولفوریک 98% (کد: CHEM-089)",
        "پلی‌پروپیلن (PP) گرید تزریقی، مناسب برای قطعات خودرو (کد: MAT-305)",
        "آلیاژ آلومینیوم 6061-T6 برای ساخت قطعات هوافضا",
        "شرایط نگهداری مواد شیمیایی در انبار: دمای زیر 25 درجه"
    ]

    metadatas = [
        {"category": "polymer", "code": "MAT-101"},
        {"category": "metal", "code": "MAT-202"},
        {"category": "chemical", "code": "CHEM-089"},
        {"category": "polymer", "code": "MAT-305"},
        {"category": "metal", "code": "AL-6061"},
        {"category": "storage", "code": "STO-001"}
    ]

    hybrid.add_documents(texts, metadatas)

    expander = QueryExpander()

    print("\n🔍 Exact code search (MAT-202):")
    results = hybrid.hybrid_search("MAT-202", top_k_initial=50, top_k_final=3)
    for r in results:
        score = r.get("rerank_score", r.get("score", 0))
        print(f"  {score:.3f}: {r['text']}")

    print("\n🔍 Conceptual search (corrosion-resistant material) without Query Expansion (dense only):")
    results = hybrid.dense_search_only("ماده مقاوم در برابر خوردگی", top_k=3)
    for r in results:
        print(f"  {r['score']:.3f}: {r['text']}")

    print("\n🔍 Conceptual search (corrosion-resistant material) with Query Expansion (hybrid):")
    results = hybrid.hybrid_search("ماده مقاوم در برابر خوردگی", top_k_initial=50, top_k_final=3)
    for r in results:
        score = r.get("rerank_score", r.get("score", 0))
        print(f"  {score:.3f}: {r['text']}")

    hybrid.close()