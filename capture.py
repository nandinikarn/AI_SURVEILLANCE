import cv2
import os

name = input("Enter person name: ")

folder = f"known_faces/{name}"

os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("Capture Face - Press SPACE", frame)

    key = cv2.waitKey(1)

    if key == 32:   # SPACE button
        filename = f"{folder}/{name}_{count}.jpg"
        cv2.imwrite(filename, frame)

        print("Saved:", filename)

        count += 1

    elif key == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()

print("Done!")