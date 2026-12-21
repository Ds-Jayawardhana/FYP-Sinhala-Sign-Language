from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
)
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "holistic_landmarker.task"
)

NUM_POSE = 33
NUM_FACE_DEFAULT = 468
NUM_FACE_WITH_IRIS = 478
NUM_HAND = 21

LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12


def ensure_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download holistic_landmarker.task once if it is not already present."""
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.part")
    print(f"Downloading holistic_landmarker.task to {model_path} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path)
        tmp_path.replace(model_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return model_path


def _landmarks_to_array(
    landmarks,
    count: int,
    include_visibility: bool = False,
) -> tuple[np.ndarray, bool]:
    cols = 4 if include_visibility else 3
    arr = np.zeros((count, cols), dtype=np.float32)
    if not landmarks:
        return arr, False

    for i, lm in enumerate(landmarks[:count]):
        arr[i, 0] = lm.x
        arr[i, 1] = lm.y
        arr[i, 2] = lm.z
        if include_visibility:
            vis = lm.visibility
            arr[i, 3] = float(vis) if vis is not None else 0.0
    return arr, True


def _normalize_frame(
    pose: np.ndarray,
    face: np.ndarray,
    left_hand: np.ndarray,
    right_hand: np.ndarray,
    has_pose: bool,
    has_face: bool,
    has_left_hand: bool,
    has_right_hand: bool,
) -> None:
    """Center and scale detected landmarks in-place using shoulder midpoint and width."""
    if not has_pose:
        return

    l_vis = pose[LEFT_SHOULDER_IDX, 3]
    r_vis = pose[RIGHT_SHOULDER_IDX, 3]
    if l_vis < 0.3 or r_vis < 0.3:
        return

    center = 0.5 * (pose[LEFT_SHOULDER_IDX, :3] + pose[RIGHT_SHOULDER_IDX, :3])
    scale = float(
        np.linalg.norm(pose[LEFT_SHOULDER_IDX, :2] - pose[RIGHT_SHOULDER_IDX, :2])
    )
    if not np.isfinite(scale) or scale < 1e-4:
        return

    pose[:, :3] = (pose[:, :3] - center) / scale
    if has_face:
        face -= center
        face /= scale
    if has_left_hand:
        left_hand -= center
        left_hand /= scale
    if has_right_hand:
        right_hand -= center
        right_hand /= scale


def _result_to_vector(result, num_face: int) -> tuple[np.ndarray, bool]:
    pose, has_pose = _landmarks_to_array(
        result.pose_landmarks, NUM_POSE, include_visibility=True
    )
    face, has_face = _landmarks_to_array(
        result.face_landmarks, num_face, include_visibility=False
    )
    left_hand, has_lh = _landmarks_to_array(
        result.left_hand_landmarks, NUM_HAND, include_visibility=False
    )
    right_hand, has_rh = _landmarks_to_array(
        result.right_hand_landmarks, NUM_HAND, include_visibility=False
    )

    _normalize_frame(
        pose, face, left_hand, right_hand, has_pose, has_face, has_lh, has_rh
    )

    vec = np.concatenate(
        [pose.ravel(), face.ravel(), left_hand.ravel(), right_hand.ravel()]
    ).astype(np.float32)
    return vec, (has_lh or has_rh)


def _resample_sequence(seq: np.ndarray, target_frames: int) -> np.ndarray:
    num_frames = seq.shape[0]
    if num_frames == 0:
        raise ValueError("Cannot resample an empty frame sequence.")
    if num_frames == target_frames:
        return seq.astype(np.float32, copy=False)
    if num_frames == 1:
        return np.repeat(seq, target_frames, axis=0).astype(np.float32)

    positions = np.linspace(0.0, num_frames - 1, target_frames)
    lo = np.floor(positions).astype(np.int64)
    hi = np.minimum(lo + 1, num_frames - 1)
    weights = (positions - lo)[:, None].astype(np.float32)
    return ((1.0 - weights) * seq[lo] + weights * seq[hi]).astype(np.float32)


def extract_dataset_landmarks(
    audit_csv: str | Path,
    raw_root: str | Path,
    out_dir: str | Path,
    target_frames: int = 32,
    max_videos: Optional[int] = None,
    model_path: Optional[str | Path] = None,
    include_iris: bool = False,
    overwrite: bool = False,
    running_mode: str = "video",
) -> pd.DataFrame:
    """
    Extract normalized MediaPipe Holistic landmarks for all videos in audit_csv.

    Parameters match the original signature so existing notebook calls keep working.
    Output shape per video: (target_frames, 1662) when include_iris=False,
    or (target_frames, 1692) when include_iris=True.
    """
    df = pd.read_csv(audit_csv)
    if max_videos is not None:
        df = df.iloc[:max_videos].reset_index(drop=True)

    raw_root_p = Path(raw_root)
    out_root_p = Path(out_dir)
    out_root_p.mkdir(parents=True, exist_ok=True)

    resolved_model = ensure_model(
        Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    )
    num_face = NUM_FACE_WITH_IRIS if include_iris else NUM_FACE_DEFAULT
    hand_start_col = NUM_POSE * 4 + num_face * 3

    use_video_mode = running_mode.lower() == "video"
    if running_mode.lower() not in {"video", "image"}:
        raise ValueError("running_mode must be 'video' or 'image'.")

    base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved_model))
    vision_running_mode = (
        mp.tasks.vision.RunningMode.VIDEO
        if use_video_mode
        else mp.tasks.vision.RunningMode.IMAGE
    )
    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=vision_running_mode,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_pose_segmentation_masks=False,
    )

    manifest: list[dict] = []
    # Strictly increasing timestamp across clips for VIDEO mode
    current_ts_ms = 0
    clip_gap_ms = 10_000

    with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as landmarker:
        for row in tqdm(df.itertuples(index=False), total=len(df), desc="Extracting"):
            rel_path = str(row.rel_path)
            class_name = getattr(row, "class_name", "")
            video_path = raw_root_p / rel_path
            out_path = out_root_p / Path(rel_path).with_suffix(".npy")

            if out_path.exists() and not overwrite:
                arr = np.load(out_path)
                hand_nonzero = float(
                    np.any(np.abs(arr[:, hand_start_col:]) > 0.0, axis=1).mean()
                )
                manifest.append(
                    {
                        "rel_path": rel_path,
                        "class_name": class_name,
                        "output_path": str(out_path),
                        "status": "skipped_existing",
                        "raw_frames": None,
                        "saved_frames": int(arr.shape[0]),
                        "features": int(arr.shape[1]),
                        "fps": None,
                        "hand_nonzero_ratio": round(hand_nonzero, 4),
                        "error": "",
                    }
                )
                continue

            if not video_path.exists():
                manifest.append(
                    {
                        "rel_path": rel_path,
                        "class_name": class_name,
                        "output_path": str(out_path),
                        "status": "missing_video",
                        "raw_frames": 0,
                        "saved_frames": 0,
                        "features": 0,
                        "fps": 0.0,
                        "hand_nonzero_ratio": 0.0,
                        "error": f"Video not found: {video_path}",
                    }
                )
                continue

            cap = cv2.VideoCapture(str(video_path))
            try:
                if not cap.isOpened():
                    raise RuntimeError(f"Failed to open video: {video_path}")

                fps = float(cap.get(cv2.CAP_PROP_FPS))
                if not np.isfinite(fps) or fps <= 0.0:
                    fps = 10.0
                frame_step_ms = max(1, round(1000.0 / fps))

                frame_vectors: list[np.ndarray] = []
                hand_hits = 0

                while True:
                    ok, bgr_frame = cap.read()
                    if not ok:
                        break

                    rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(rgb_frame),
                    )

                    if use_video_mode:
                        result = landmarker.detect_for_video(mp_image, current_ts_ms)
                        current_ts_ms += frame_step_ms
                    else:
                        result = landmarker.detect(mp_image)

                    vec, hand_present = _result_to_vector(result, num_face)
                    frame_vectors.append(vec)
                    if hand_present:
                        hand_hits += 1

                if use_video_mode:
                    current_ts_ms += clip_gap_ms

                if not frame_vectors:
                    raise RuntimeError("No frames decoded from video.")

                seq = np.stack(frame_vectors, axis=0)
                resampled = _resample_sequence(seq, target_frames)

                out_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(out_path, resampled)

                hand_ratio = hand_hits / len(frame_vectors)
                manifest.append(
                    {
                        "rel_path": rel_path,
                        "class_name": class_name,
                        "output_path": str(out_path),
                        "status": "ok",
                        "raw_frames": len(frame_vectors),
                        "saved_frames": int(resampled.shape[0]),
                        "features": int(resampled.shape[1]),
                        "fps": round(fps, 2),
                        "hand_nonzero_ratio": round(hand_ratio, 4),
                        "error": "",
                    }
                )
            except Exception as exc:
                if use_video_mode:
                    current_ts_ms += clip_gap_ms
                manifest.append(
                    {
                        "rel_path": rel_path,
                        "class_name": class_name,
                        "output_path": str(out_path),
                        "status": "error",
                        "raw_frames": 0,
                        "saved_frames": 0,
                        "features": 0,
                        "fps": 0.0,
                        "hand_nonzero_ratio": 0.0,
                        "error": str(exc),
                    }
                )
            finally:
                cap.release()

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(out_root_p / "manifest.csv", index=False)
    return manifest_df