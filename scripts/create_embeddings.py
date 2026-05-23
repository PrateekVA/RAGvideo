import json
import os
from sentence_transformers import SentenceTransformer
import chromadb

CHUNKS_PATH = "data/chunks/chunks.json"
DB_PATH = "data/vectordb/chroma"
COLLECTION_NAME = "video_chunks"

os.makedirs(DB_PATH, exist_ok=True)

# Load chunks
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks")

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ IMPORTANT: Persistent client
client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(name=COLLECTION_NAME)

texts = [chunk["text"] for chunk in chunks]
ids = [str(chunk["id"]) for chunk in chunks]

print("Creating embeddings...")
embeddings = model.encode(texts, show_progress_bar=True)

collection.add(
    documents=texts,
    embeddings=embeddings.tolist(),
    ids=ids
)

print(f"Stored {len(texts)} embeddings in ChromaDB (persisted to disk).")
