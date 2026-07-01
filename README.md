# AI Surveillance

Lightweight AI surveillance project for local camera capture, face recognition, and notification.

## Requirements

- Python 3.10+
- Recommended: create a virtual environment
- Install dependencies (example):

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Note: If `requirements.txt` is not present, install packages you need such as `opencv-python`, `torch`, and `numpy`.

## Quick start

1. Add known faces under `known_faces/` (one folder per person with images).
2. Place your model weights (e.g. `yolo11n.pt`) in the repo root or `models/`.
3. Run the main script:

```bash
python main.py
```

## Repository layout

- `capture.py` — camera capture logic
- `facerecognizer.py` — face recognition utilities
- `encodesface.py` — face encoding helpers
- `notifier.py` — send notifications
- `stream_server.py` — stream results over HTTP
- `known_faces/` — reference images
- `logs/`, `snapshots/` — runtime outputs

## Notes

- Add any API keys or secrets to a `.env` file (already ignored).
- Large model files are ignored by `.gitignore`; keep them out of git.

If you'd like, I can generate a `requirements.txt` and example `.env` next.
