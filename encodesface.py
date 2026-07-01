"""
encode_faces.py
---------------
Run this script ONCE to generate encodings.pkl from your known_faces/ photos.
Run it AGAIN whenever you add a new person.

Usage:
    python encode_faces.py
"""

import face_recognition
import os
import pickle
from pathlib import Path

# ── Config ────────────────────────────────────────────────
KNOWN_FACES_DIR = "known_faces"   # folder with person subfolders
ENCODINGS_FILE  = "encodings.pkl" # output file

# ── Storage ───────────────────────────────────────────────
known_encodings = []
known_names     = []
skipped         = []

print("=" * 50)
print("  Face Encoder — ai_surveillance")
print("=" * 50)

# check folder exists
if not os.path.exists(KNOWN_FACES_DIR):
    print(f"\n❌ '{KNOWN_FACES_DIR}' folder not found!")
    print(f"   Create it and add person subfolders first.")
    print(f"   Example: known_faces/Nandini/photo1.jpg")
    exit()

# loop through each person folder
for person_folder in sorted(Path(KNOWN_FACES_DIR).iterdir()):
    if not person_folder.is_dir():
        continue

    name = person_folder.name
    print(f"\n👤 Processing: {name}")

    # collect jpg + png files
    photo_files = list(person_folder.glob("*.jpg")) + \
                  list(person_folder.glob("*.jpeg")) + \
                  list(person_folder.glob("*.png"))

    if not photo_files:
        print(f"   ⚠  No photos found in {person_folder} — skipping")
        continue

    person_count = 0

    for img_path in photo_files:
        print(f"   📸 {img_path.name} ...", end=" ")

        try:
            # load image
            image = face_recognition.load_image_file(str(img_path))

            # find face encodings
            encodings = face_recognition.face_encodings(image)

            if len(encodings) == 0:
                print("⚠  no face detected — skipping")
                skipped.append(str(img_path))
                continue

            if len(encodings) > 1:
                print(f"⚠  {len(encodings)} faces found — using first only")

            known_encodings.append(encodings[0])
            known_names.append(name)
            person_count += 1
            print("✅ encoded")

        except Exception as e:
            print(f"❌ error: {e}")
            skipped.append(str(img_path))

    print(f"   → {person_count} encodings added for {name}")

# ── Save to file ──────────────────────────────────────────
if not known_encodings:
    print("\n❌ No faces encoded. Check your photos and try again.")
    exit()

data = {
    "encodings": known_encodings,
    "names"    : known_names,
}

with open(ENCODINGS_FILE, "wb") as f:
    pickle.dump(data, f)

# ── Summary ───────────────────────────────────────────────
unique_people = list(set(known_names))
print("\n" + "=" * 50)
print(f"✅ Encoding complete!")
print(f"   Total faces encoded : {len(known_encodings)}")
print(f"   People recognised   : {unique_people}")
print(f"   Saved to            : {ENCODINGS_FILE}")
if skipped:
    print(f"\n⚠  Skipped {len(skipped)} photos:")
    for s in skipped:
        print(f"   - {s}")
print("=" * 50)
print("\nNext step: python main.py")