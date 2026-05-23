from sentence_transformers import SentenceTransformer
import chromadb

DB_PATH = "data/vectordb/chroma"
COLLECTION_NAME = "video_chunks"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ IMPORTANT: Persistent client
client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_collection(name=COLLECTION_NAME)

while True:
    query = input("\nAsk a question (or type 'exit'): ")
    if query.lower() == "exit":
        break

    query_embedding = model.encode([query])

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=3
    )

    print("\nTop matching chunks:\n")
    for doc in results["documents"][0]:
        print("-" * 50)
        print(doc)
