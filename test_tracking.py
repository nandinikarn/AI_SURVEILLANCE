"""
test_tracking.py
-----------------
Third thing to run. Adds ByteTrack on top of YOLO detection so each object
gets a persistent ID number that survives across frames -- watch the number
next to "person" stay the same as you move around, instead of changing
every frame.

Still no Telegram/email alerts yet -- that's the final step.

Run:
    python test_tracking.py

Press 'q' to quit.
"""

import cv2
from ultralytics import YOLO

CAMERA_INDEX = 0

print("Loading YOLO model...")
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}")

print("Running. Press 'q' to quit. Watch the ID number stay stable.")
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # model.track() instead of model() -- this runs detection AND tracking
    # together. persist=True keeps the same tracker state between frames
    # instead of resetting it every call (which would assign new IDs every time).
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",  # ships inside ultralytics, no extra install
        verbose=False,
    )
    annotated_frame = results[0].plot()  # plot() now also draws the ID number

    cv2.imshow("Tracking Test", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()