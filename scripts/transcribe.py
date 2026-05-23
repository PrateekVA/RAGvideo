import whisper
import os
import json

AUDIO_PATH = "data/audio/sample.wav"
RAW_TEXT_PATH = "data/transcripts/raw.txt"
SEGMENTS_PATH = "data/transcripts/segments.json"

os.makedirs("data/transcripts", exist_ok=True)

model = whisper.load_model("base")
result = model.transcribe(AUDIO_PATH)

# Save raw full text
with open(RAW_TEXT_PATH, "w", encoding="utf-8") as f:
    f.write(result["text"])

# Save structured segments
with open(SEGMENTS_PATH, "w", encoding="utf-8") as f:
    json.dump(result["segments"], f, indent=2)

print("Saved raw text and segments.")
