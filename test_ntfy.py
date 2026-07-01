"""
test_ntfy.py
-------------
Sends ONE test notification to your phone. Run this BEFORE running the
full surveillance system, to confirm your topic name is correct.

Run:
    python test_ntfy.py
"""

import requests
import config

if not config.NTFY_ENABLED:
    print("NTFY_TOPIC is not set in your .env file.")
    print("Add a line like: NTFY_TOPIC=home-cam-alerts-x7f2k9")
    raise SystemExit(1)

url = f"{config.NTFY_SERVER}/{config.NTFY_TOPIC}"
print(f"Sending test notification to: {url}")

response = requests.post(
    url,
    data="This is a test alert from your surveillance project.".encode("utf-8"),
    headers={"Title": "Test alert".encode("utf-8")},
    timeout=10,
)

if response.ok:
    print("Sent! Check your phone now.")
else:
    print(f"Something went wrong: {response.status_code} {response.text}")