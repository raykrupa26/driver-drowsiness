import cv2
import numpy as np
import mediapipe as mp
import time

# --- Helper math -----------------------------------------------------------
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def EAR(pts):
    # EAR = (||p2–p6|| + ||p3–p5||) / (2 * ||p1–p4||)
    return (euclidean(pts[1], pts[5]) + euclidean(pts[2], pts[4])) / (2.0 * euclidean(pts[0], pts[3]) + 1e-6)

# --- MediaPipe setup -------------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE = [33,160,158,133,153,144]
RIGHT_EYE = [263,387,385,362,380,373]

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as mesh:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mesh.process(rgb)

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            left = [(lm[i].x*w, lm[i].y*h) for i in LEFT_EYE]
            right = [(lm[i].x*w, lm[i].y*h) for i in RIGHT_EYE]
            ear_left, ear_right = EAR(left), EAR(right)
            ear = (ear_left + ear_right)/2

            # Draw small green dots around eyes
            for (x,y) in left + right:
                cv2.circle(frame, (int(x), int(y)), 1, (0,255,0), -1)

            cv2.putText(frame, f"EAR: {ear:.3f}", (30,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        cv2.imshow("EAR Live", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
