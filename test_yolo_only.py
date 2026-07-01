"""
test_yolo_only.py
------------------
Second thing to run. Adds YOLO object detection on top of the working
webcam feed from test_webcam.py. Still no tracking, no Telegram, no alerts --
just: does it correctly draw a box around you and label it "person"?

First run will automatically download the model file (~5-6 MB), so it
needs an internet connection once.

Run:
    python test_yolo_only.py

Press 'q' to quit.
"""

import cv2
from ultralytics import YOLO

CAMERA_INDEX = 0

print("Loading YOLO model (first run downloads it automatically)...")
model = YOLO("yolo11n.pt")  # "n" = nano, smallest/fastest version

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}")

print("Running. Press 'q' to quit.")
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Run detection on this single frame. No tracking yet -- just raw boxes.
    results = model(frame, verbose=False)
    result = results[0]

    # result.plot() draws all the boxes + labels + confidence scores for us
    annotated_frame = result.plot()

    cv2.imshow("YOLO Detection Test", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()