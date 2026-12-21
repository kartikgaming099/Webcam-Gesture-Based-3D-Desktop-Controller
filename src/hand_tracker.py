from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import core, vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
FINGERTIPS = {4, 8, 12, 16, 20}


def get_model() -> str:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading hand_landmarker.task...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


def main() -> None:
    options = vision.HandLandmarkerOptions(
        base_options=core.base_options.BaseOptions(model_asset_path=get_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam")
        exit(1)

    show_numbers = False
    start_time = time.perf_counter()
    last_ts = -1
    prev_time = start_time
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # mirror the webcam feed
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        now = time.perf_counter()
        dt = now - prev_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
        prev_time = now

        # MediaPipe expects RGB and strictly increasing timestamps
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((now - start_time) * 1000)
        if ts_ms <= last_ts:
            ts_ms = last_ts + 1
        last_ts = ts_ms

        result = landmarker.detect_for_video(mp_image, ts_ms)

        for idx, hand in enumerate(result.hand_landmarks):
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]

            for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                cv2.line(frame, pts[conn.start], pts[conn.end], (200, 220, 255), 2)

            for i, (x, y) in enumerate(pts):
                color = (80, 255, 140) if i in FINGERTIPS else (255, 120, 90)
                cv2.circle(frame, (x, y), 6 if i in FINGERTIPS else 4, color, -1)
                if show_numbers:
                    cv2.putText(
                        frame,
                        str(i),
                        (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1,
                    )

            if idx < len(result.handedness) and result.handedness[idx]:
                label = result.handedness[idx][0].category_name
                wx, wy = pts[0]
                cv2.putText(
                    frame,
                    label,
                    (wx - 20, wy + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (80, 255, 140),
                    2,
                )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f} | Hands: {len(result.hand_landmarks)} | I: numbers | Q: quit",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 150),
            2,
        )

        cv2.imshow("Hand Tracker", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("i"), ord("I")):
            show_numbers = not show_numbers

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
