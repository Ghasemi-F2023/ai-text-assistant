"""
QdrantRAG module for managing collections and vector search with Qdrant.
Uses the BAAI/bge-m3 model with FlagEmbedding (loaded from local path).
"""

import os
import logging
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import numpy as np
from FlagEmbedding import BGEM3FlagModel

# Logger setup
logger = logging.getLogger(__name__)

class QdrantRAG:
    """
    RAG management class using Qdrant and the BAAI/bge-m3 model (local).
    """
    def __init__(
        self,
        collection_name: str = "documents",
        vector_size: int = 1024,                     # bge-m3 output dimension = 1024
        distance: Distance = Distance.COSINE,
        host: str = "localhost",
        port: int = 6333,
        model_path: str = "./bge-m3-model",           # Local path to the model
        recreate_collection: bool = False,
        use_fp16: bool = True                         # Reduce memory usage
    ):
        """
        Initialize Qdrant client and create the collection if needed.
        """
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.distance = distance
        self.model_path = model_path
        self.use_fp16 = use_fp16

        # Connect to Qdrant
        self.client = QdrantClient(host=host, port=port)
        logger.info(f"✅ Connected to Qdrant at {host}:{port}")

        # Load the bge-m3 model from local path
        try:
            self.encoder = BGEM3FlagModel(
                model_path,
                use_fp16=use_fp16,
                device='cpu'                           # Fallback to CPU if no GPU
            )
            logger.info(f"✅ Loaded BGEM3FlagModel from local path: {model_path} (use_fp16={use_fp16})")
        except Exception as e:
            logger.error(f"❌ Failed to load model from {model_path}: {e}")
            raise

        # Check and initialize the collection
        self._init_collection(recreate_collection)

    def _init_collection(self, recreate: bool):
        """Create or reset the collection."""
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
        """Create a new collection with the specified parameters."""
        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=self.distance
                )
            )
            logger.info(f"✅ Collection '{self.collection_name}' created successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to create collection: {e}")
            raise

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Convert texts to dense embeddings using BGEM3FlagModel.
        Output: array of shape (number of texts, 1024).
        """
        if not texts:
            return np.array([])
        # bge-m3 can return multiple vector types; we use dense only.
        output = self.encoder.encode(
            texts,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )
        # output['dense_vecs'] contains the dense embeddings
        dense_vecs = output['dense_vecs']
        return dense_vecs

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
        batch_size: int = 100
    ) -> List[str]:
        """
        Add documents to the collection.

        Args:
            texts: List of document texts.
            metadatas: List of metadata dictionaries for each text (optional).
            ids: List of custom IDs (must be integers or UUIDs).
            batch_size: Batch size for upload.

        Returns:
            List of stored IDs as strings.
        """
        if not texts:
            logger.warning("⚠️ No texts provided.")
            return []

        # Generate embeddings
        logger.info(f"🔍 Encoding {len(texts)} texts...")
        embeddings = self.encode_texts(texts)

        # Prepare points
        points = []
        for i, (text, vec) in enumerate(zip(texts, embeddings)):
            if ids and i < len(ids):
                point_id = ids[i]   # User-provided ID (must be integer or UUID)
            else:
                point_id = i        # Use integer (0, 1, 2, ...)

            payload = {"text": text}
            if metadatas and i < len(metadatas):
                payload.update(metadatas[i])

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vec.tolist(),
                    payload=payload
                )
            )

        # Upload in batches
        total = len(points)
        for i in range(0, total, batch_size):
            batch = points[i:i+batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
            logger.info(f"📤 Uploaded batch {i//batch_size + 1}/{(total-1)//batch_size + 1}")

        logger.info(f"✅ Added {total} documents to collection '{self.collection_name}'.")
        # Return IDs as strings for compatibility
        return [str(p.id) for p in points]

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        return_vectors: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Search for the given query in the collection (compatible with recent qdrant-client versions).
        """
        # Encode the query
        query_embedding = self.encode_texts([query])[0]

        # Use query_points instead of search (new method)
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
            score_threshold=score_threshold,
            with_vectors=return_vectors,
            with_payload=True
        ).points   # Results are in the .points attribute

        # Format results
        results = []
        for hit in search_result:
            result = {
                "id": hit.id,
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                "metadata": {k: v for k, v in hit.payload.items() if k != "text"}
            }
            if return_vectors:
                result["vector"] = hit.vector
            results.append(result)

        logger.info(f"🔎 Query '{query[:50]}...' returned {len(results)} results.")
        return results

    def get_stats(self) -> Dict[str, Any]:
        """
        Get collection statistics (compatible with recent Qdrant versions).
        """
        try:
            collection_info = self.client.get_collection(self.collection_name)
            params = collection_info.config.params

            points_count = getattr(collection_info, 'points_count', 0)
            vectors_count = getattr(collection_info, 'vectors_count', points_count)
            segments_count = getattr(collection_info, 'segments_count', 0)
            status = getattr(collection_info, 'status', 'unknown')
            disk_usage = getattr(collection_info, 'disk_usage', 'N/A')

            # Extract distance type
            distance_str = "N/A"
            try:
                if hasattr(params, 'vectors'):
                    vectors = params.vectors
                    if isinstance(vectors, dict) and vectors:
                        first_vector = next(iter(vectors.values()))
                        if hasattr(first_vector, 'distance'):
                            distance_str = str(first_vector.distance)
                    elif hasattr(vectors, 'distance'):
                        distance_str = str(vectors.distance)
                elif hasattr(params, 'distance'):
                    distance_str = str(params.distance)
            except Exception as e:
                logger.debug(f"Could not extract distance: {e}")

            # Extract vector size
            vector_size = "N/A"
            try:
                if hasattr(params, 'vectors'):
                    vectors = params.vectors
                    if isinstance(vectors, dict) and vectors:
                        first_vector = next(iter(vectors.values()))
                        if hasattr(first_vector, 'size'):
                            vector_size = first_vector.size
                    elif hasattr(vectors, 'size'):
                        vector_size = vectors.size
                elif hasattr(params, 'size'):
                    vector_size = params.size
            except Exception as e:
                logger.debug(f"Could not extract vector size: {e}")

            stats = {
                "name": self.collection_name,
                "points_count": points_count,
                "vectors_count": vectors_count,
                "segments_count": segments_count,
                "status": status,
                "vector_size": vector_size,
                "distance": distance_str,
                "disk_usage": disk_usage
            }
            return stats
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {"error": str(e)}

    def delete_collection(self):
        """Delete the collection."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"🗑️ Collection '{self.collection_name}' deleted.")
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")

    def close(self):
        """Close the Qdrant connection."""
        try:
            self.client.close()
            logger.info("🔒 Qdrant client closed.")
        except Exception as e:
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


# ====== Usage example ======
if __name__ == "__main__":
    # Ensure logs directory exists
    os.makedirs("logs", exist_ok=True)

    # Configure logging to write to both console and logs/qdrant_rag.log
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('logs/qdrant_rag.log', encoding='utf-8')
        ]
    )

    # Test connection with the new model (local path)
    rag = QdrantRAG(
        collection_name="test_bge_local",
        host="localhost",
        port=6333,
        model_path="./bge-m3-model",
        recreate_collection=True,
        use_fp16=True
    )

    # Add some Persian documents
    texts = [
        "تهران پایتخت ایران است و بزرگترین شهر کشور محسوب می‌شود.",
        "تبریز از شهرهای تاریخی ایران و مرکز استان آذربایجان شرقی است.",
        "اصفهان با معماری اسلامی و میدان نقش جهان شهرت جهانی دارد.",
        "شیراز شهر شعر و ادب فارسی و آرامگاه حافظ و سعدی در آن قرار دارد."
    ]
    rag.add_documents(texts, metadatas=[{"source": "wiki"}] * len(texts))

    # Search
    results = rag.search("مرکز ایران کجاست؟", top_k=2)
    for r in results:
        print(f"Score: {r['score']:.3f} - Text: {r['text']}")

    # Statistics
    stats = rag.get_stats()
    print("\n📊 Collection statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    rag.close()