"""
test_webcam.py
---------------
The very first thing to run. No YOLO, no tracking, nothing AI-related yet.
This ONLY checks: can Python see your webcam and show a live video window?

If this doesn't work, nothing else in the project will either — so fix
this first before moving on.

Run:
    python test_webcam.py

Press 'q' to quit.
"""

import cv2

CAMERA_INDEX = 0  # try 1 or 2 if 0 doesn't open your camera

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"Could not open camera at index {CAMERA_INDEX}.")
    print("Try changing CAMERA_INDEX to 1 or 2, or check camera permissions.")
else:
    print("Camera opened successfully. Press 'q' in the window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read a frame.")
            break

        cv2.imshow("Webcam Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()