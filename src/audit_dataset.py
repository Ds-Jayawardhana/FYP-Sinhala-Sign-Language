from pathlib import Path
import cv2
import pandas as pd


def audit_video_dataset(root_dir: str, output_csv: str) -> pd.DataFrame:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root.resolve()}")

    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    video_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in video_exts
    )

    records = []
    for vid in video_files:
        # Assumes structure: root/<class_name>/<video_file>
        class_name = vid.parent.name if vid.parent != root else "UNKNOWN"

        cap = cv2.VideoCapture(str(vid))
        is_open = cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS) if is_open else 0.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_open else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if is_open else 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if is_open else 0
        cap.release()

        duration_sec = (frame_count / fps) if fps > 0 else 0.0

        records.append(
            {
                "class_name": class_name,
                "filename": vid.name,
                "rel_path": str(vid.relative_to(root)),
                "readable": is_open and frame_count > 0,
                "fps": round(fps, 2),
                "frame_count": frame_count,
                "width": width,
                "height": height,
                "duration_sec": round(duration_sec, 2),
            }
        )

    df = pd.DataFrame(records)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"=== AUDIT SUMMARY: {root} ===")
    print(f"Total videos found   : {len(df)}")
    if len(df) == 0:
        print("No video files found. Check your folder path.")
        return df

    print(f"Readable videos      : {df['readable'].sum()}")
    print(f"Corrupted/empty      : {(~df['readable']).sum()}")
    print(f"Unique classes       : {df['class_name'].nunique()}")

    class_counts = df.groupby("class_name").size()
    print(
        f"Videos per class     : min={class_counts.min()}, "
        f"median={class_counts.median():.1f}, max={class_counts.max()}"
    )
    print(
        f"Frame count (median) : {df['frame_count'].median():.0f} "
        f"(min={df['frame_count'].min()}, max={df['frame_count'].max()})"
    )
    print(f"FPS values           : {sorted(df['fps'].unique().tolist())[:5]}")
    print(f"Sample filenames     : {df['filename'].head(5).tolist()}")
    print(f"Saved full report to : {output_csv}")
    return df


if __name__ == "__main__":
    audit_video_dataset(
        root_dir="data/raw/ssl400",
        output_csv="results/ssl400_audit.csv",
    )