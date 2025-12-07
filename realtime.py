import os
import cv2
import mediapipe as mp
import time
from datetime import datetime
import csv

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Data directory
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
os.makedirs(DATA_DIR, exist_ok=True)

# Landmark indices for convenience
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
    Convert MediaPipe 21 hand landmarks into a numerical feature vector for SVM.
    Output: np.array of shape (~57,)
    """

    # collect all raw normalized mediapipe coords into an array
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32)

    # normalize
    wrist = pts[WRIST].copy()
    pts_rel = pts - wrist  # subtract wrist coords from all points

    # 3) Scale normalization 
    middle_base = pts_rel[MIDDLE_BASE]
    hand_scale = np.linalg.norm(middle_base) + 1e-6  # avoid zero division
    pts_norm = pts_rel / hand_scale

    # 42 flattended coords
    feat_coords = pts_norm.flatten()

    # 5 distances from wrist to finger tips
    dists = []
    for tip_idx in FINGER_TIPS:
        tip_vec = pts_rel[tip_idx]
        d = np.linalg.norm(tip_vec) / hand_scale
        dists.append(d)
    feat_dists = np.array(dists, dtype=np.float32)

    #5 angles of fingers
    angles = []
    for base_idx, tip_idx in zip(FINGER_BASES, FINGER_TIPS):
        v = pts_rel[tip_idx] - pts_rel[base_idx]
        angle = np.arctan2(v[1], v[0])
        angles.append(angle)
    feat_angles = np.array(angles, dtype=np.float32)

    # 5 binary features: finger up or down
    finger_up = []

    finger_definitions = [
        (INDEX_BASE, INDEX_MID, INDEX_TIP),
        (MIDDLE_BASE, MIDDLE_MID, MIDDLE_TIP),
        (RING_BASE, RING_MID, RING_TIP),
        (PINKY_BASE, PINKY_MID, PINKY_TIP),
    ]

    for (base_idx, mid_idx, tip_idx) in finger_definitions:
        tip_y, mid_y, base_y = pts_norm[tip_idx, 1], pts_norm[mid_idx, 1], pts_norm[base_idx, 1]
        is_up = (tip_y < mid_y) and (mid_y < base_y)
        finger_up.append(float(is_up))

    # Simple thumb heuristic
    thumb_extended = np.linalg.norm(pts_norm[THUMB_TIP] - pts_norm[THUMB_BASE]) > 0.25
    finger_up.insert(0, float(thumb_extended))

    feat_binary = np.array(finger_up, dtype=np.float32)

    # FINAL FEATURE VECTOR
    features = np.concatenate([feat_coords, feat_dists, feat_angles, feat_binary], axis=0)

    return features


def main():

# === Gesture key bindings ===
    GESTURE_KEYS = {
        ord('0'): "no_gesture",
        ord('1'): "thumbs_up",
        ord('2'): "point",
        ord('3'): "fist",
        ord('4'): "open_hand",
        ord('5'): "thumbs_down"
    }

    sample_counts = {label: 0 for label in GESTURE_KEYS.values()}

    # === Prepare output CSV ===
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(DATA_DIR, f"hand_gestures_{timestamp}.csv")
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)

    header_written = False




    # Initialize MediaPipe Hands and drawing utils
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    # Open webcam 
    cap = cv2.VideoCapture(0)

    # Optional: set resolution 
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # FPS tracking
    prev_time = 0

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # convert to RGB for merdiapipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # To improve performance mark frame as not writeable
            frame_rgb.flags.writeable = False
            results = hands.process(frame_rgb)

            # Draw back to BGR for OpenCV
            frame_rgb.flags.writeable = True
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            # If hands detected:
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks on the frame
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )
                    #featrure extraction:
                    features = extract_features_from_hand(hand_landmarks)
                    print("Features vector length:", len(features))
                    print("First 5 features:", features[:5])

                    key = cv2.waitKey(1) & 0xFF

                    # If user presses 'q', exit
                    if key == ord('q'):
                        break

                    # If user presses a gesture key AND a hand is detected
                    if key in GESTURE_KEYS:
                        label = GESTURE_KEYS[key]

                        # Write header once, after we know feature size
                        if not header_written:
                            n_features = len(features)
                            header = ["gesture"] + [f"feat_{i}" for i in range(n_features)]
                            csv_writer.writerow(header)
                            header_written = True

                        # Save row: gesture + features
                        csv_writer.writerow([label] + features.tolist())
                        csv_file.flush()

                        sample_counts[label] += 1
                        print(f"Saved sample for '{label}'. Total: {sample_counts[label]}")


                    #print landmark
                    wrist = hand_landmarks.landmark[0]
                    #convert to pixel coordinates
                    h, w, _ = frame.shape
                    wrist_px = int(wrist.x * w), int(wrist.y * h)
                    cv2.circle(frame, wrist_px, 5, (0, 255, 0), -1)

            # FPS calculation
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if prev_time != 0 else 0
            prev_time = curr_time

            # Put FPS text on frame
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Show the frame
            cv2.imshow("Hand Gesture Pipeline - Live", frame)

            # q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    csv_file.close()
    print("Data saved to:", csv_path)
    print("Final sample counts:", sample_counts)
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
