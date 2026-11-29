# Dragoon AI
Local, offline-first voice assistant (qwen3.5:2b via Ollama) with intent classification, memory, and a safety-tiered agent tool loop. CPU-only, solo build, phased 0–10 development.

## Voice input

Install the project dependencies:

```powershell
uv pip install -r requirements.txt
```

PyAudio, which provides microphone capture, is installed automatically on
Python versions below 3.14. On Python 3.14 it is skipped because building it
from source on Windows requires PortAudio development headers (`portaudio.h`).
Use Python 3.13 for microphone mode, or install/configure PortAudio before
installing PyAudio manually.

Start the assistant in microphone mode (requires PyAudio):

```powershell
python Tests/main.py
```

For headless testing without a microphone, pass one command directly:

```powershell
python Tests/main.py --text "Calculate 12 + 7" --no-tts
```
