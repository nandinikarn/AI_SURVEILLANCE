"""
config.py
---------
Loads all settings from the .env file.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- ntfy.sh (no signup, no token needed) ---
NTFY_SERVER = os.getenv("NTFY_SERVER", "https://ntfy.sh")
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "")
NTFY_ENABLED = bool(NTFY_TOPIC)

# --- Camera ---
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))

# --- Detection model ---
MODEL_WEIGHTS = os.getenv("MODEL_WEIGHTS", "yolo11n.pt")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.45"))
TRACKER_CONFIG = os.getenv("TRACKER_CONFIG", "bytetrack.yaml")

# Which class names trigger an alert. Empty = alert on anything.
ALERT_CLASSES = {
    c.strip().lower()
    for c in os.getenv("ALERT_CLASSES", "person").split(",")
    if c.strip()
}

# Minimum seconds between two alerts, so it doesn't spam you.
ALERT_COOLDOWN_SECONDS = float(os.getenv("ALERT_COOLDOWN_SECONDS", "30"))

# --- Storage ---
SNAPSHOT_DIR = os.getenv("SNAPSHOT_DIR", "snapshots")
LOG_DIR = os.getenv("LOG_DIR", "logs")

os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

STREAM_PORT = int(os.getenv("STREAM_PORT", "5000"))
STREAM_FPS = int(os.getenv("STREAM_FPS", "10"))
STREAM_USERNAME = os.getenv("STREAM_USERNAME", "Nandini")
STREAM_PASSWORD = os.getenv("STREAM_PASSWORD", "1234")