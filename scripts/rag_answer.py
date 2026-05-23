from sentence_transformers import SentenceTransformer
import chromadb
import requests
import json

# -----------------------
# Config
# -----------------------
DB_PATH = "data/vectordb/chroma"
COLLECTION_NAME = "video_chunks"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "phi3:mini"

# -----------------------
# Load models
# -----------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(name=COLLECTION_NAME)

# -----------------------
# Helper: ask Ollama
# -----------------------
def ask_llm(prompt):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]

# -----------------------
# RAG loop
# -----------------------
while True:
    question = input("\nAsk a question (or 'exit'): ")
    if question.lower() == "exit":
        break

    # 1. Embed question
    q_embedding = embedder.encode([question])

    # 2. Retrieve relevant chunks
    results = collection.query(
        query_embeddings=q_embedding.tolist(),
        n_results=3
    )

    context = "\n\n".join(results["documents"][0])

    # 3. Build prompt (VERY IMPORTANT)
    prompt = f"""
You are answering questions ONLY using the context below.
If the answer is not present, say "I don't know based on the video".

Context:
{context}

Question:
{question}

Answer:
"""

    # 4. Generate answer
    answer = ask_llm(prompt)
    print("\nAnswer:\n", answer)
