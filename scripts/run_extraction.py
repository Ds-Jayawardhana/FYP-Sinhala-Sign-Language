from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extract_landmarks import extract_dataset_landmarks


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _write_env_snapshot(out_path: Path, args: argparse.Namespace) -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            pkg: _pkg_version(pkg)
            for pkg in ["mediapipe", "numpy", "opencv-python", "pandas", "tqdm"]
        },
        "config": {
            "audit_csv": str(args.audit_csv),
            "raw_root": str(args.raw_root),
            "out_dir": str(args.out_dir),
            "target_frames": args.target_frames,
            "include_iris": args.include_iris,
            "running_mode": args.running_mode,
            "overwrite": args.overwrite,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def _audit_saved_arrays(
    manifest: pd.DataFrame,
    target_frames: int,
    expected_features: int,
) -> dict:
    valid_rows = manifest.loc[manifest["status"].isin(["ok", "skipped_existing"])]

    bad_shape: list[str] = []
    non_finite: list[str] = []
    missing_npy: list[str] = []
    zero_hand_clips: list[str] = []

    for row in valid_rows.itertuples(index=False):
        npy_path = Path(row.output_path)
        if not npy_path.exists():
            missing_npy.append(str(row.rel_path))
            continue

        arr = np.load(npy_path, allow_pickle=False)
        if arr.shape != (target_frames, expected_features):
            bad_shape.append(f"{row.rel_path}: {arr.shape}")
        if not np.isfinite(arr).all():
            non_finite.append(str(row.rel_path))
        if float(row.hand_nonzero_ratio) == 0.0:
            zero_hand_clips.append(str(row.rel_path))

    return {
        "checked_files": int(len(valid_rows)),
        "missing_npy": missing_npy,
        "bad_shape": bad_shape,
        "non_finite": non_finite,
        "zero_hand_clips": zero_hand_clips,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bulk MediaPipe 1.5 HolisticLandmarker extraction for SSL400."
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=PROJECT_ROOT / "results" / "ssl400_audit_clean.csv",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "ssl400",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "landmarks" / "ssl400",
    )
    parser.add_argument("--target-frames", type=int, default=32)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--include-iris", action="store_true")
    parser.add_argument(
        "--running-mode",
        choices=["video", "image"],
        default="video",
        help="'video' tracks within a clip; 'image' is stateless per frame (no cross-clip carryover).",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.audit_csv.exists():
        raise FileNotFoundError(
            f"Clean audit CSV not found: {args.audit_csv}. "
            "Filter ssl400_audit.csv to 'Dataset - Original/' first."
        )

    env_path = PROJECT_ROOT / "results" / "extraction_env.json"
    env_info = _write_env_snapshot(env_path, args)
    print("Environment:", json.dumps(env_info["packages"]))
    print(
        f"Mode: {args.running_mode} | Target frames: {args.target_frames} | "
        f"Iris: {args.include_iris} | Overwrite: {args.overwrite}"
    )

    t0 = time.perf_counter()
    manifest = extract_dataset_landmarks(
        audit_csv=args.audit_csv,
        raw_root=args.raw_root,
        out_dir=args.out_dir,
        target_frames=args.target_frames,
        max_videos=args.max_videos,
        include_iris=args.include_iris,
        overwrite=args.overwrite,
        running_mode=args.running_mode,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0

    expected_features = 1692 if args.include_iris else 1662
    audit = _audit_saved_arrays(manifest, args.target_frames, expected_features)

    summary = {
        "elapsed_minutes": round(elapsed_min, 2),
        "total_rows": int(len(manifest)),
        "status_counts": {k: int(v) for k, v in manifest["status"].value_counts().to_dict().items()},
        "mean_hand_nonzero_ratio": round(float(manifest["hand_nonzero_ratio"].mean()), 4),
        "median_hand_nonzero_ratio": round(float(manifest["hand_nonzero_ratio"].median()), 4),
        "error_count": int((manifest["error"].fillna("") != "").sum()),
        "integrity": {
            "checked_files": audit["checked_files"],
            "missing_npy_count": len(audit["missing_npy"]),
            "bad_shape_count": len(audit["bad_shape"]),
            "non_finite_count": len(audit["non_finite"]),
            "zero_hand_count": len(audit["zero_hand_clips"]),
            "sample_bad_shape": audit["bad_shape"][:5],
            "sample_non_finite": audit["non_finite"][:5],
            "sample_zero_hand": audit["zero_hand_clips"][:10],
        },
    }

    report_path = PROJECT_ROOT / "results" / "extraction_health_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Extraction Health Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved env snapshot : {env_path}")
    print(f"Saved health report: {report_path}")
    print(f"Saved manifest     : {args.out_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()