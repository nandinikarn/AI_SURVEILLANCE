"""
surveillance.py
----------------
The core real-time pipeline:

  webcam frame -> YOLO detection -> ByteTrack/BoT-SORT tracking ->
  draw boxes + IDs -> if alert-worthy class appears -> notify (cooldown-limited)
  -> also streamed live over HTTP for remote viewing

Run:
    python main.py

Press 'q' in the video window to quit.
"""

import time
import logging
import threading                          # ← NEW
from pathlib import Path

import cv2
from ultralytics import YOLO

import config
from notifier import notify
import stream_server
from facerecognizer import FaceRecognizer  # ← NEW

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(Path(config.LOG_DIR) / "surveillance.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("surveillance")


class Surveillance:
    def __init__(self):
        log.info("Loading model: %s", config.MODEL_WEIGHTS)
        self.model = YOLO(config.MODEL_WEIGHTS)

        # ── NEW: load face recognizer ─────────────────────
        log.info("Loading face recognizer...")
        self.recognizer   = FaceRecognizer("encodings.pkl", tolerance=0.5)
        self.id_to_name   = {}   # {track_id: "Nandini (92%)"}
        self.last_checked = {}   # {track_id: frame_count}
        self.frame_count  = 0
        self.RECHECK_EVERY = 30  # re-identify every 30 frames per person
        # ─────────────────────────────────────────────────

        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {config.CAMERA_INDEX}. "
                "Check the index, permissions, or that another app isn't using it."
            )

        self._last_alert_time_by_class: dict[str, float] = {}
        self._alerted_track_ids: set[int] = set()
        self._consecutive_frames_by_class: dict[str, int] = {}
        self.MIN_CONSECUTIVE_FRAMES = 3

        stream_server.start_server_in_background()

    def _is_alert_class(self, class_name: str) -> bool:
        if not config.ALERT_CLASSES:
            return True
        return class_name.lower() in config.ALERT_CLASSES

    def _update_debounce_counts(self, labels_seen_this_frame: set[str]):
        for label in list(self._consecutive_frames_by_class.keys()):
            if label not in labels_seen_this_frame:
                self._consecutive_frames_by_class[label] = 0
        for label in labels_seen_this_frame:
            self._consecutive_frames_by_class[label] = (
                self._consecutive_frames_by_class.get(label, 0) + 1
            )

    def _maybe_alert(self, frame, detections: list[dict]):
        labels_this_frame = {d["label"] for d in detections}
        self._update_debounce_counts(labels_this_frame)

        now = time.time()
        confirmed_new_events = []

        for det in detections:
            label, track_id = det["label"], det["track_id"]

            if self._consecutive_frames_by_class.get(label, 0) < self.MIN_CONSECUTIVE_FRAMES:
                continue
            if track_id in self._alerted_track_ids:
                continue
            last_time = self._last_alert_time_by_class.get(label, 0.0)
            if now - last_time < config.ALERT_COOLDOWN_SECONDS:
                continue

            confirmed_new_events.append((label, track_id))
            self._alerted_track_ids.add(track_id)
            self._last_alert_time_by_class[label] = now

        if not confirmed_new_events:
            return

        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        snapshot_path = str(Path(config.SNAPSHOT_DIR) / f"alert_{timestamp}.jpg")
        cv2.imwrite(snapshot_path, frame)

        # ── NEW: build caption with real names ───────────
        # collect recognised names for the track IDs in this alert
        recognised_names = []
        for label, track_id in confirmed_new_events:
            name = self.id_to_name.get(track_id, None)
            if name and name not in ("Unknown", "identifying..."):
                recognised_names.append(name.split("(")[0].strip())
            else:
                recognised_names.append(label)   # fallback to class label

        unique_names = sorted(set(recognised_names))
        caption = (
            f"Detected: {', '.join(unique_names)} "
            f"at {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        # ─────────────────────────────────────────────────

        log.info("ALERT -> %s (track ids: %s)", caption, [tid for _, tid in confirmed_new_events])
        notify(caption, image_path=snapshot_path)

    # ── NEW: background face recognition helper ───────────
    def _run_recognition_async(self, track_id, frame_copy, box):
        """Runs face recognition in a background thread so video stays smooth."""
        name = self.recognizer.recognize(frame_copy, box=box)
        self.id_to_name[track_id] = name
        if name != "Unknown":
            log.info("Recognised: %s (track #%d)", name, track_id)
    # ─────────────────────────────────────────────────────

    def run(self):
        log.info("Starting surveillance loop. Press 'q' to quit.")
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    log.warning("Failed to read frame from camera; retrying...")
                    time.sleep(0.5)
                    continue

                # ── NEW: increment frame counter ──────────
                self.frame_count += 1
                # ─────────────────────────────────────────

                results = self.model.track(
                    frame,
                    persist=True,
                    conf=config.CONF_THRESHOLD,
                    tracker=config.TRACKER_CONFIG,
                    verbose=False,
                )
                result = results[0]

                detections = []
                current_track_ids = set()

                if result.boxes is not None and result.boxes.id is not None:
                    boxes      = result.boxes.xyxy.cpu().numpy()
                    track_ids  = result.boxes.id.int().cpu().tolist()
                    class_ids  = result.boxes.cls.int().cpu().tolist()
                    confs      = result.boxes.conf.cpu().tolist()

                    for box, track_id, cls_id, conf in zip(boxes, track_ids, class_ids, confs):
                        label = self.model.names[cls_id]
                        x1, y1, x2, y2 = map(int, box)
                        current_track_ids.add(track_id)

                        # ── NEW: run face recognition for 'person' class ──
                        if label == "person":
                            should_check = (
                                track_id not in self.id_to_name or
                                self.frame_count - self.last_checked.get(track_id, 0)
                                > self.RECHECK_EVERY
                            )
                            if should_check:
                                self.last_checked[track_id] = self.frame_count
                                threading.Thread(
                                    target=self._run_recognition_async,
                                    args=(
                                        track_id,
                                        frame.copy(),
                                        (x1, y1, x2, y2)
                                    ),
                                    daemon=True
                                ).start()

                        # get cached name (or fallback to label)
                        face_name = self.id_to_name.get(track_id, None)
                        if label == "person" and face_name:
                            display_name = face_name          # "Nandini (94%)"
                        else:
                            display_name = label              # "person", "car" etc
                        # ─────────────────────────────────────────────────

                        # ── box color: green=known, yellow=unknown person,
                        #              white=other class ───────────────────
                        if label == "person":
                            if face_name and face_name != "Unknown":
                                box_color = (0, 255, 0)    # green  — known
                            else:
                                box_color = (0, 165, 255)  # orange — unknown
                        else:
                            box_color = (255, 255, 255)    # white  — other

                        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                        # label with solid background so it's always readable
                        label_text = f"{display_name} #{track_id} {conf:.2f}"
                        (lw, lh), _ = cv2.getTextSize(
                            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                        cv2.rectangle(
                            frame,
                            (x1, max(0, y1 - lh - 10)),
                            (x1 + lw, y1),
                            box_color, -1)
                        cv2.putText(
                            frame,
                            label_text,
                            (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 0),   # black text on colored bg
                            2,
                        )

                        if self._is_alert_class(label):
                            detections.append({
                                "label"   : label,
                                "track_id": track_id
                            })

                self._alerted_track_ids &= current_track_ids
                self._maybe_alert(frame, detections)

                stream_server.update_frame(frame)

                cv2.imshow("AI Surveillance", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    log.info("Quit signal received.")
                    break
        finally:
            self.cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    Surveillance().run()