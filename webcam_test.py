import cv2

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Try index 1 or enable Camera access in System Settings > Privacy & Security > Camera.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    cv2.putText(frame, "Press ESC to quit", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Webcam Test", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
