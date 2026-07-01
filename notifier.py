"""
notifier.py
-----------
Sends a push notification to your phone via ntfy.sh.
No signup, no token -- just a plain HTTP request to your topic.
"""

import logging
from pathlib import Path

import requests
import config

log = logging.getLogger("notifier")


def send_ntfy_alert(caption: str, image_path: str | None = None):
    if not config.NTFY_ENABLED:
        log.warning("NTFY_TOPIC not set in .env -- skipping alert.")
        return
    try:
        url = f"{config.NTFY_SERVER}/{config.NTFY_TOPIC}"

        if image_path and Path(image_path).exists():
            with open(image_path, "rb") as f:
                response = requests.put(
                    url,
                    data=f.read(),
                    headers={
                        "Title": "Surveillance Alert".encode("utf-8"),
                        "Filename": Path(image_path).name,
                        "Message": caption.encode("utf-8"),
                    },
                    timeout=10,
                )
        else:
            response = requests.post(
                url,
                data=caption.encode("utf-8"),
                headers={"Title": "Surveillance Alert".encode("utf-8")},
                timeout=10,
            )

        response.raise_for_status()
        log.info("ntfy alert sent: %s", caption)
    except Exception as e:
        log.error("ntfy alert failed: %s", e)


def notify(caption: str, image_path: str | None = None):
    """Single entry point used by the main surveillance loop."""
    send_ntfy_alert(caption, image_path)