import sys, platform, cv2, mediapipe as mp

def open_cam():
    # Prefer AVFoundation on macOS
    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else 0
    # Try a few indices
    for idx in (0, 1, 2):
        cap = cv2.VideoCapture(idx, backend) if backend else cv2.VideoCapture(idx)
        if cap.isOpened():
            return cap
        cap.release()
    return None

mp_face_mesh = mp.solutions.face_mesh
cap = open_cam()
if cap is None:
    raise RuntimeError(
        "Could not open any webcam (tried 0/1/2). "
        "Close Zoom/Meet/FaceTime, then try again. "
        "Also check System Settings > Privacy & Security > Camera and allow your terminal/VS Code."
    )

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame. Is another app using the camera?")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = face_mesh.process(rgb)
        rgb.flags.writeable = True

        if results.multi_face_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                results.multi_face_landmarks[0],
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
            )
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                results.multi_face_landmarks[0],
                mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_iris_connections_style()
            )

        cv2.putText(frame, "FaceMesh - ESC to quit", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Face Landmarks", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()

