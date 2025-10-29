import cv2
import numpy as np
import mediapipe as mp
import time
import simpleaudio as sa

# --- Helper functions ------------------------------------------------------
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def EAR(pts):
    return (euclidean(pts[1], pts[5]) + euclidean(pts[2], pts[4])) / (2.0 * euclidean(pts[0], pts[3]) + 1e-6)

def play_beep(path="alarm.wav"):
    try:
        wave_obj = sa.WaveObject.from_wave_file(path)
        wave_obj.play()
    except Exception as e:
        print("⚠️ Could not play alarm:", e)

# --- MediaPipe setup -------------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE = [33,160,158,133,153,144]
RIGHT_EYE = [263,387,385,362,380,373]

EAR_THRESH = 0.23      # Tune between 0.20–0.27 based on your EAR values
SLEEP_TIME = 1.5       # seconds eyes must stay closed
COOLDOWN = 3.0         # seconds between alerts

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

low_start = None
last_alarm = 0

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

        current_ear = None
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            left = [(lm[i].x*w, lm[i].y*h) for i in LEFT_EYE]
            right = [(lm[i].x*w, lm[i].y*h) for i in RIGHT_EYE]
            ear_left, ear_right = EAR(left), EAR(right)
            current_ear = (ear_left + ear_right)/2

            for (x,y) in left + right:
                cv2.circle(frame, (int(x), int(y)), 1, (0,255,0), -1)

            now = time.time()
            if current_ear < EAR_THRESH:
                if low_start is None:
                    low_start = now
                elif now - low_start >= SLEEP_TIME and (now - last_alarm) > COOLDOWN:
                    cv2.putText(frame, "DROWSY!", (30,80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 4)
                    play_beep("alarm.wav")   # Put alarm.wav in same folder
                    last_alarm = now
            else:
                low_start = None

        if current_ear is not None:
            cv2.putText(frame, f"EAR: {current_ear:.3f}", (30,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        cv2.imshow("Drowsiness Alert", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

cap.release()
cv2.destroyAllWindows()
