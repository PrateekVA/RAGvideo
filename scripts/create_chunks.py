import json
import os

SEGMENTS_PATH = "data/transcripts/segments.json"
CHUNKS_PATH = "data/chunks/chunks.json"

os.makedirs("data/chunks", exist_ok=True)

MAX_WORDS = 200
OVERLAP = 50

with open(SEGMENTS_PATH, "r", encoding="utf-8") as f:
    segments = json.load(f)

chunks = []
current_chunk = []
current_word_count = 0
chunk_id = 0

for seg in segments:
    words = seg["text"].split()
    word_count = len(words)

    if current_word_count + word_count > MAX_WORDS:
        chunk_text = " ".join(current_chunk)
        chunks.append({
            "id": chunk_id,
            "text": chunk_text
        })
        chunk_id += 1

        # overlap
        current_chunk = current_chunk[-OVERLAP:]
        current_word_count = len(current_chunk)

    current_chunk.extend(words)
    current_word_count += word_count

# last chunk
if current_chunk:
    chunks.append({
        "id": chunk_id,
        "text": " ".join(current_chunk)
    })

with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2)

print(f"Created {len(chunks)} chunks.")
