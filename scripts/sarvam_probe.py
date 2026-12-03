"""Probe the Sarvam STT API: which model names are accepted (never prints the key)."""
import io
import math
import struct
import sys
import wave

import requests

key = open(sys.argv[1]).read().strip()
buf = io.BytesIO()
with wave.open(buf, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(b"".join(struct.pack("<h", int(3000 * math.sin(i / 8))) for i in range(16000 * 2)))
for model in sys.argv[2:]:
    r = requests.post("https://api.sarvam.ai/speech-to-text", headers={"api-subscription-key": key},
                      files={"file": ("a.wav", buf.getvalue(), "audio/wav")},
                      data={"model": model, "language_code": "hi-IN", "mode": "transcribe"}, timeout=60)
    print(model, r.status_code, r.text[:300])
