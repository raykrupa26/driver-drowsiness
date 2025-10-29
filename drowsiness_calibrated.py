import cv2, time, numpy as np, mediapipe as mp, simpleaudio as sa
# ---------- helpers ----------
def euclid(a,b): return np.linalg.norm(np.array(a)-np.array(b))
def EAR(pts):   return (euclid(pts[1],pts[5]) + euclid(pts[2],pts[4])) / (2.0*euclid(pts[0],pts[3]) + 1e-6)
def play_beep():
    try: sa.WaveObject.from_wave_file("alarm.wav").play()
    except: print("⚠️ alarm.wav missing (no sound).")

LEFT  = [33,160,158,133,153,144]
RIGHT = [263,387,385,362,380,373]

mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)
if not cap.isOpened(): raise RuntimeError("Camera not available")

# --- params you can tweak ---
HOLD_SEC   = 1.5     # how long EAR must stay low
COOLDOWN   = 3.0
SMOOTH_N   = 5       # moving average window
OFFSET     = 0.06    # threshold = baselineEAR - OFFSET (safer than a ratio)

baselineEAR = None
threshold   = 0.23       # temporary until calibrated
low_start   = None
last_alarm  = 0
ear_hist    = []

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5) as mesh:
    while True:
        ok, frame = cap.read()
        if not ok: break
        h,w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mesh.process(rgb)

        ear = None
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            L = [(lm[i].x*w, lm[i].y*h) for i in LEFT]
            R = [(lm[i].x*w, lm[i].y*h) for i in RIGHT]
            ear = (EAR(L) + EAR(R))/2
            # smooth EAR
            ear_hist.append(ear)
            if len(ear_hist) > SMOOTH_N: ear_hist.pop(0)
            ear = sum(ear_hist)/len(ear_hist)
            # draw small dots
            for (x,y) in L+R: cv2.circle(frame,(int(x),int(y)),1,(0,255,0),-1)

            # drowsiness logic (uses calibrated threshold if available)
            now = time.time()
            active_thresh = threshold
            if baselineEAR is not None:
                active_thresh = max(0.12, baselineEAR - OFFSET)  # floor for safety

            if ear is not None and ear < active_thresh:
                if low_start is None: low_start = now
                elif now-low_start >= HOLD_SEC and (now-last_alarm) > COOLDOWN:
                    cv2.putText(frame,"DROWSY!",(30,90),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),4)
                    play_beep(); last_alarm = now
            else:
                low_start = None

        # ---------- HUD ----------
        cv2.putText(frame, f"EAR: {0 if ear is None else ear:.3f}", (30,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        if baselineEAR is None:
            cv2.putText(frame, "Press C to CALIBRATE (look straight, eyes open ~2s)", (30, h-60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)
            cv2.putText(frame, f"Temp THRESH={threshold:.2f}  HOLD={HOLD_SEC:.1f}s", (30, h-25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)
        else:
            act = max(0.12, baselineEAR - OFFSET)
            cv2.putText(frame, f"Baseline={baselineEAR:.3f}  THRESH={act:.3f}  HOLD={HOLD_SEC:.1f}s",
                        (30, h-25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)

        cv2.imshow("Drowsiness (Calibrated)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key in (ord('c'), ord('C')):
            # ---- calibration: collect ~2s of EAR with eyes open ----
            print("Calibrating... Look straight with eyes open.")
            samples = []
            t0 = time.time()
            while time.time() - t0 < 2.0:
                ok2, f2 = cap.read()
                if not ok2: break
                rgb2 = cv2.cvtColor(f2, cv2.COLOR_BGR2RGB)
                r2 = mesh.process(rgb2)
                if r2.multi_face_landmarks:
                    lm2 = r2.multi_face_landmarks[0].landmark
                    L2 = [(lm2[i].x*w, lm2[i].y*h) for i in LEFT]
                    R2 = [(lm2[i].x*w, lm2[i].y*h) for i in RIGHT]
                    samples.append( (EAR(L2)+EAR(R2))/2 )
            if samples:
                baselineEAR = float(np.median(samples))
                print(f"✅ Baseline EAR = {baselineEAR:.3f}  → threshold ≈ {max(0.12, baselineEAR - OFFSET):.3f}")
            else:
                print("⚠️ Calibration failed; try again in good lighting.")

cap.release()
cv2.destroyAllWindows()
