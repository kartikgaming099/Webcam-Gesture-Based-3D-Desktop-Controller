import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit(1)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # mirror the webcam feed
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape
    cv2.putText(
        frame,
        f"{w}x{h} | Press Q to quit",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 150),
        2,
    )

    cv2.imshow("Webcam Feed", frame)

    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
        break

cap.release()
cv2.destroyAllWindows()
