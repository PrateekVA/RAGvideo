import ffmpeg
import os

VIDEO_PATH = "data/video/sample.mp4"
AUDIO_PATH = "data/audio/sample.wav"

os.makedirs("data/audio", exist_ok=True)

(
    ffmpeg
    .input(VIDEO_PATH)
    .output(AUDIO_PATH, ac=1, ar=16000)
    .overwrite_output()
    .run()
)

print("Audio extracted successfully.")
