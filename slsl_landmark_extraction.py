
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def convert_landmarks(landmarks, number_of_points, pose=False):
    """Convert one landmark group into a fixed-size numeric vector."""
    columns = 4 if pose else 3
    values = np.zeros((number_of_points, columns), dtype=np.float32)

    if landmarks:
        for i, point in enumerate(landmarks.landmark[:number_of_points]):
            values[i] = (
                [point.x, point.y, point.z, point.visibility]
                if pose else [point.x, point.y, point.z]
            )

    return values.flatten()


def extract_landmarks(video_path, output_path, frames=30, preview_path=None):
    """Extract four landmark streams from a video and save them."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 1:
        capture.release()
        raise ValueError("The video has no readable frames.")

    frame_numbers = np.linspace(0, total_frames - 1, frames, dtype=int)
    names = ["left_hand", "right_hand", "pose", "face"]
    features = {name: [] for name in names}
    holistic = mp.solutions.holistic
    drawing = mp.solutions.drawing_utils
    writer = None

    try:
        with holistic.Holistic(
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as model:
            for frame_number in frame_numbers:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
                success, frame = capture.read()
                if not success:
                    continue

                result = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                features["left_hand"].append(
                    convert_landmarks(result.left_hand_landmarks, 21)
                )
                features["right_hand"].append(
                    convert_landmarks(result.right_hand_landmarks, 21)
                )
                features["pose"].append(
                    convert_landmarks(result.pose_landmarks, 33, pose=True)
                )
                features["face"].append(
                    convert_landmarks(result.face_landmarks, 468)
                )

                if preview_path:
                    drawing.draw_landmarks(
                        frame, result.pose_landmarks, holistic.POSE_CONNECTIONS
                    )
                    drawing.draw_landmarks(
                        frame, result.left_hand_landmarks,
                        mp.solutions.hands.HAND_CONNECTIONS
                    )
                    drawing.draw_landmarks(
                        frame, result.right_hand_landmarks,
                        mp.solutions.hands.HAND_CONNECTIONS
                    )
                    drawing.draw_landmarks(
                        frame, result.face_landmarks,
                        mp.solutions.face_mesh.FACEMESH_CONTOURS
                    )
                    if writer is None:
                        Path(preview_path).parent.mkdir(parents=True, exist_ok=True)
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"),
                            12, (w, h)
                        )
                    writer.write(frame)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    # Repeat the final extracted frame if the video could not provide all frames.
    for name in names:
        if not features[name]:
            raise RuntimeError("No frames were successfully processed.")
        while len(features[name]) < frames:
            features[name].append(features[name][-1].copy())
        features[name] = np.asarray(features[name][:frames], dtype=np.float32)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **features)

    print(f"Saved features: {output_path}")
    for name, array in features.items():
        print(f"{name:12s}: {array.shape}")

    return features


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--output", default="output/landmarks.npz")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--preview", default="output/landmark_preview.mp4")
    args = parser.parse_args()

    extract_landmarks(args.video, args.output, args.frames, args.preview)
