from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

# Upper-body pose indices (nose, shoulders, elbows, wrists, hips)
POSE_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24]  # 9 keypoints
# Face non-manual cue indices (eyebrows, eyes, lips, nose tip)
FACE_IDX = [
    # Eyebrows
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # Left & Right Eyes
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    # Mouth outer contour
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    # Nose tip & chin
    1, 4, 152, 10,
]  # 46 keypoints

TARGET_FRAMES = 32


def _landmarks_to_array(landmarks, indices=None) -> np.ndarray:
    if landmarks is None:
        return None
    pts = landmarks.landmark
    if indices is None:
        return np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
    return np.array([[pts[i].x, pts[i].y, pts[i].z] for i in indices], dtype=np.float32)


def _normalize_frame(lh, rh, pose, face):
    """Center all keypoints on shoulder midpoint and scale by shoulder width."""
    if pose is not None:
        l_sh, r_sh = pose[1], pose[2]  # indices 11 and 12 in POSE_IDX
        center = (l_sh + r_sh) / 2.0
        scale = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
        if scale < 1e-4:
            scale = 1.0
    else:
        center = np.zeros(3, dtype=np.float32)
        scale = 1.0

    def norm(arr, expected_n):
        if arr is None:
            return np.zeros((expected_n, 3), dtype=np.float32)
        return (arr - center) / scale

    hands = np.concatenate([norm(lh, 21), norm(rh, 21)], axis=0)  # (42, 3)
    pose_n = norm(pose, len(POSE_IDX))                             # (9, 3)
    face_n = norm(face, len(FACE_IDX))                             # (46, 3)
    return hands, pose_n, face_n


def _resample_sequence(seq: np.ndarray, target_len: int = TARGET_FRAMES) -> np.ndarray:
    """Uniformly sample or pad a (T, D) sequence to exactly target_len frames."""
    cur_len = seq.shape[0]
    if cur_len == 0:
        return np.zeros((target_len, seq.shape[1]), dtype=np.float32)
    if cur_len == target_len:
        return seq
    idxs = np.linspace(0, cur_len - 1, target_len).round().astype(int)
    return seq[idxs]


def extract_dataset_landmarks(
    audit_csv: str,
    raw_root: str,
    out_dir: str,
    target_frames: int = TARGET_FRAMES,
    max_videos: int = None,
) -> pd.DataFrame:
    df = pd.read_csv(audit_csv)
    df = df[df["readable"] == True].reset_index(drop=True)
    if max_videos is not None:
        df = df.head(max_videos)

    raw_root_p = Path(raw_root)
    out_root_p = Path(out_dir)
    out_root_p.mkdir(parents=True, exist_ok=True)

    mp_holistic = mp.solutions.holistic
    manifest = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting landmarks"):
            vid_path = raw_root_p / row["rel_path"]
            stem = Path(row["filename"]).stem
            save_dir = out_root_p / str(row["class_name"]) / stem
            save_dir.mkdir(parents=True, exist_ok=True)

            hands_out = save_dir / "hands.npy"
            pose_out = save_dir / "pose.npy"
            face_out = save_dir / "face.npy"

            # Skip if already extracted (safe to resume if interrupted)
            if hands_out.exists() and pose_out.exists() and face_out.exists():
                manifest.append({
                    "class_name": row["class_name"],
                    "video": row["filename"],
                    "landmark_dir": str(save_dir),
                })
                continue

            cap = cv2.VideoCapture(str(vid_path))
            h_frames, p_frames, f_frames = [], [], []

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = holistic.process(rgb)

                lh = _landmarks_to_array(res.left_hand_landmarks)
                rh = _landmarks_to_array(res.right_hand_landmarks)
                pose = _landmarks_to_array(res.pose_landmarks, POSE_IDX)
                face = _landmarks_to_array(res.face_landmarks, FACE_IDX)

                h, p, f = _normalize_frame(lh, rh, pose, face)
                h_frames.append(h.reshape(-1))
                p_frames.append(p.reshape(-1))
                f_frames.append(f.reshape(-1))

            cap.release()

            h_arr = _resample_sequence(np.array(h_frames, dtype=np.float32), target_frames)
            p_arr = _resample_sequence(np.array(p_frames, dtype=np.float32), target_frames)
            f_arr = _resample_sequence(np.array(f_frames, dtype=np.float32), target_frames)

            np.save(hands_out, h_arr)
            np.save(pose_out, p_arr)
            np.save(face_out, f_arr)

            manifest.append({
                "class_name": row["class_name"],
                "video": row["filename"],
                "landmark_dir": str(save_dir),
                "hand_nonzero_ratio": round(float((np.abs(h_arr).sum(axis=1) > 0).mean()), 3),
            })

    manifest_df = pd.DataFrame(manifest)
    manifest_path = out_root_p / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"Done! Saved {len(manifest_df)} videos to {out_root_p}")
    return manifest_df


if __name__ == "__main__":
    extract_dataset_landmarks(
        audit_csv="results/ssl400_audit.csv",
        raw_root="data/raw/ssl400",
        out_dir="data/landmarks/ssl400",
        target_frames=32,
    )