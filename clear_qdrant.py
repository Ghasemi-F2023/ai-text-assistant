from qdrant_client import QdrantClient

client = QdrantClient(host="localhost", port=6333)
collection_name = "fire_department_docs"

if client.collection_exists(collection_name):
    client.delete_collection(collection_name)
    print(f"✅ Collection '{collection_name}' حذف شد.")
    
    # ایجاد مجدد (اختیاری - اگر می‌خواهید بعداً استفاده کنید)
    from qdrant_client.http.models import VectorParams, Distance
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
    )
    print(f"✅ Collection '{collection_name}' دوباره ساخته شد.")
else:
    print("⚠️ Collection وجود ندارد.")