import os
import csv
from datetime import datetime

import numpy as np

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
    Same as in realtime.py.
    Takes an object with .landmark list of 21 items, each with .x and .y.
    Returns ~57-dim feature vector.
    """

    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark],
                   dtype=np.float32)

    # translation: wrist -> origin
    wrist = pts[WRIST].copy()
    pts_rel = pts - wrist

    # scale: use wrist -> middle base distance
    middle_base = pts_rel[MIDDLE_BASE]
    hand_scale = np.linalg.norm(middle_base) + 1e-6
    pts_norm = pts_rel / hand_scale

    # 42 normalized coords
    feat_coords = pts_norm.flatten()

    # 5 distances wrist -> tips
    dists = []
    for tip_idx in FINGER_TIPS:
        tip_vec = pts_rel[tip_idx]
        d = np.linalg.norm(tip_vec) / hand_scale
        dists.append(d)
    feat_dists = np.array(dists, dtype=np.float32)

    # 5 finger orientation angles
    angles = []
    for base_idx, tip_idx in zip(FINGER_BASES, FINGER_TIPS):
        v = pts_rel[tip_idx] - pts_rel[base_idx]
        angle = np.arctan2(v[1], v[0])
        angles.append(angle)
    feat_angles = np.array(angles, dtype=np.float32)

    # 5 binary "finger up" flags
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

# ====== Dummy classes to mimic MediaPipe's hand_landmarks object ======

class DummyLandmark:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.z = 0.0

class DummyHandLandmarks:
    def __init__(self, pts_xy):
        # pts_xy: (21, 2) array
        self.landmark = [DummyLandmark(x, y) for (x, y) in pts_xy]


def main():
    # --- Paths ---
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    EXTERNAL_DIR = os.path.join(PROJECT_ROOT, "data", "external")
    RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
    os.makedirs(RAW_DIR, exist_ok=True)

    keypoint_csv_path = os.path.join(EXTERNAL_DIR, "keypoint.csv")
    label_csv_path = os.path.join(EXTERNAL_DIR, "keypoint_classifier_label.csv")

    # --- Load label names from kinivi file ---
    # Each line in keypoint_classifier_label.csv is the label name for class id
    label_id_to_name = {}
    with open(label_csv_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            name = line.strip()
            if name != "":
                label_id_to_name[idx] = name

    print("Kinivi label id -> name mapping:")
    for i, name in label_id_to_name.items():
        print(f"  {i}: {name}")

    # --- Map kinivi labels -> your internal gesture names ---
    # Adjust this mapping if you rename things.
    LABEL_MAP = {
        0: "open_hand",  # 'Open'
        1: "fist",       # 'Close'
        2: "point",      # 'Pointer'
        # 3: 'OK' -> we ignore for now
    }

    # --- Prepare output CSV path ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv_path = os.path.join(RAW_DIR, f"hand_gestures_kinivi_{timestamp}.csv")

    # --- Process keypoint.csv ---
    total_rows = 0
    used_rows = 0

    with open(keypoint_csv_path, "r", encoding="utf-8") as fin, \
         open(out_csv_path, "w", newline="", encoding="utf-8") as fout:

        reader = csv.reader(fin)
        writer = csv.writer(fout)

        header_written = False

        for row in reader:
            total_rows += 1

            if len(row) < 43:
                continue  # skip malformed

            # first column is numeric label id
            try:
                label_id = int(row[0])
            except ValueError:
                continue

            if label_id not in LABEL_MAP:
                # ignore classes we don't care about (e.g., 'OK')
                continue

            gesture_name = LABEL_MAP[label_id]

            # remaining 42 values are x0, y0, x1, y1, ..., x20, y20
            coords = list(map(float, row[1:43]))
            if len(coords) != 42:
                continue

            pts_xy = np.array(coords, dtype=np.float32).reshape(21, 2)

            # build dummy hand landmarks object and extract features
            dummy_hand = DummyHandLandmarks(pts_xy)
            features = extract_features_from_hand(dummy_hand)

            # write header once
            if not header_written:
                n_feats = len(features)
                header = ["gesture"] + [f"feat_{i}" for i in range(n_feats)]
                writer.writerow(header)
                header_written = True

            writer.writerow([gesture_name] + features.tolist())
            used_rows += 1

    print(f"Processed {total_rows} rows from kinivi keypoint.csv")
    print(f"Used {used_rows} rows (after label filtering)")
    print(f"Output written to: {out_csv_path}")


if __name__ == "__main__":
    main()
