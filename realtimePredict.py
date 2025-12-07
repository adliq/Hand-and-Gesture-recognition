import cv2
import mediapipe as mp
import numpy as np
import time
import os
import joblib

# ====== Paths ======
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "data", "models", "svm_gesture_model.pkl")

# ====== Load trained SVM model ======
bundle = joblib.load(MODEL_PATH)
clf = bundle["model"]
known_classes = bundle["classes"]
print("Loaded model. Classes:", known_classes)

# ====== Landmark indices and feature extractor (same as training!) ======
WRIST = 0
THUMB_BASE, THUMB_MID, THUMB_MID2, THUMB_TIP = 1, 2, 3, 4
INDEX_BASE, INDEX_MID, INDEX_MID2, INDEX_TIP = 5, 6, 7, 8
MIDDLE_BASE, MIDDLE_MID, MIDDLE_MID2, MIDDLE_TIP = 9, 10, 11, 12
RING_BASE, RING_MID, RING_MID2, RING_TIP = 13, 14, 15, 16
PINKY_BASE, PINKY_MID, PINKY_MID2, PINKY_TIP = 17, 18, 19, 20

FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_BASES = [THUMB_BASE, INDEX_BASE, MIDDLE_BASE, RING_BASE, PINKY_BASE]


def extract_features_from_hand(hand_landmarks):
    """
    Same feature extractor used during training.
    Returns a ~57-d feature vector as np.array.
    """
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark],
                   dtype=np.float32)

    # Translation: wrist at origin
    wrist = pts[WRIST].copy()
    pts_rel = pts - wrist

    # Scale: wrist -> middle base distance
    middle_base = pts_rel[MIDDLE_BASE]
    hand_scale = np.linalg.norm(middle_base) + 1e-6
    pts_norm = pts_rel / hand_scale

    # A) Flattened normalized coordinates (42)
    feat_coords = pts_norm.flatten()

    # B) Distances wrist -> each fingertip (5)
    dists = []
    for tip_idx in FINGER_TIPS:
        tip_vec = pts_rel[tip_idx]
        d = np.linalg.norm(tip_vec) / hand_scale
        dists.append(d)
    feat_dists = np.array(dists, dtype=np.float32)

    # C) Finger orientation angles (5)
    angles = []
    for base_idx, tip_idx in zip(FINGER_BASES, FINGER_TIPS):
        v = pts_rel[tip_idx] - pts_rel[base_idx]
        angle = np.arctan2(v[1], v[0])
        angles.append(angle)
    feat_angles = np.array(angles, dtype=np.float32)

    # D) Binary finger-up flags (5)
    finger_up = []
    finger_defs = [
        (INDEX_BASE, INDEX_MID, INDEX_TIP),
        (MIDDLE_BASE, MIDDLE_MID, MIDDLE_TIP),
        (RING_BASE, RING_MID, RING_TIP),
        (PINKY_BASE, PINKY_MID, PINKY_TIP),
    ]

    for (base_idx, mid_idx, tip_idx) in finger_defs:
        tip_y = pts_norm[tip_idx, 1]
        mid_y = pts_norm[mid_idx, 1]
        base_y = pts_norm[base_idx, 1]
        is_up = (tip_y < mid_y) and (mid_y < base_y)
        finger_up.append(float(is_up))

    thumb_len = np.linalg.norm(pts_norm[THUMB_TIP] - pts_norm[THUMB_BASE])
    thumb_extended = thumb_len > 0.25
    finger_up.insert(0, float(thumb_extended))

    feat_binary = np.array(finger_up, dtype=np.float32)

    features = np.concatenate(
        [feat_coords, feat_dists, feat_angles, feat_binary],
        axis=0
    )
    return features


def main():
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = 0
    last_label = "no_hand"

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = hands.process(frame_rgb)
            frame_rgb.flags.writeable = True
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            # Default if no hand
            current_label = "no_hand"

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]

                # Draw landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                # Extract features and predict
                features = extract_features_from_hand(hand_landmarks)
                features = features.reshape(1, -1)
                pred = clf.predict(features)[0]
                current_label = str(pred)

            last_label = current_label

            # FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if prev_time != 0 else 0
            prev_time = curr_time

            # Overlay text
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.putText(frame, f"Gesture: {last_label}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Hand Gesture - Live Prediction", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
