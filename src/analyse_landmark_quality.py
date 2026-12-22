
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


# ==========================================================
# 1. Project configuration
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_AUDIT_CSV = (
    PROJECT_ROOT / "results" / "ssl400_audit_clean.csv"
)

DEFAULT_LANDMARK_DIR = (
    PROJECT_ROOT / "data" / "landmarks" / "ssl400"
)

DEFAULT_REPORT_DIR = (
    PROJECT_ROOT / "results" / "landmark_quality" / "ssl400"
)

TARGET_FRAMES = 32
EXPECTED_FEATURES = 1662
EPSILON = 1e-8

# Landmark feature boundaries
POSE_SLICE = slice(0, 132)
FACE_SLICE = slice(132, 1536)
LEFT_HAND_SLICE = slice(1536, 1599)
RIGHT_HAND_SLICE = slice(1599, 1662)

QUALITY_CATEGORIES = [
    "no_hands",
    "very_low",
    "low",
    "moderate",
    "good",
    "excellent",
]


# ==========================================================
# 2. Read and validate the audit CSV
# ==========================================================

def load_audit_csv(audit_path: Path) -> pd.DataFrame:
    """
    Load audit metadata while preserving legitimate sign labels
    that Pandas might otherwise interpret as missing values.
    """

    if not audit_path.is_file():
        raise FileNotFoundError(
            f"Audit CSV not found: {audit_path}"
        )

    # Preserve literal class names such as None, NA and NULL.
    audit = pd.read_csv(
        audit_path,
        keep_default_na=False,
        dtype={
            "rel_path": str,
            "class_name": str,
        },
    )

    required_columns = {
        "rel_path",
        "class_name",
    }

    missing_columns = (
        required_columns - set(audit.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required CSV columns: {missing_columns}"
        )

    if audit.empty:
        raise ValueError("Audit CSV is empty.")

    # Detect genuinely empty or whitespace-only values.
    missing_mask = (
        audit["rel_path"].isna()
        | audit["class_name"].isna()
        | audit["rel_path"].str.strip().eq("")
        | audit["class_name"].str.strip().eq("")
    )

    if missing_mask.any():

        print("\n=== INVALID AUDIT ROWS ===")

        print(
            audit.loc[
                missing_mask,
                ["rel_path", "class_name"],
            ].to_string(index=False)
        )

        raise ValueError(
            f"Audit CSV contains {missing_mask.sum()} "
            "rows with genuinely missing paths or labels."
        )

    # Check duplicate video paths.
    duplicate_mask = audit["rel_path"].duplicated(
        keep=False
    )

    if duplicate_mask.any():

        print("\n=== DUPLICATE VIDEO PATHS ===")

        print(
            audit.loc[
                duplicate_mask,
                ["rel_path", "class_name"],
            ].to_string(index=False)
        )

        raise ValueError(
            "Audit CSV contains duplicate video paths."
        )

    # Check whether multiple videos would map to the
    # same extracted NumPy file.
    feature_paths = audit["rel_path"].map(
        lambda path: str(
            Path(path).with_suffix(".npy")
        )
    )

    collision_mask = feature_paths.duplicated(
        keep=False
    )

    if collision_mask.any():

        print("\n=== FEATURE PATH COLLISIONS ===")

        print(
            audit.loc[
                collision_mask,
                ["rel_path", "class_name"],
            ].to_string(index=False)
        )

        raise ValueError(
            "Multiple videos map to the same feature file."
        )

    return audit


# ==========================================================
# 3. Landmark coverage calculation
# ==========================================================

def modality_presence(
    features: np.ndarray,
) -> np.ndarray:
    """
    Return a Boolean array indicating which saved time steps
    contain nonzero features for a particular modality.

    This measures nonzero feature coverage, not necessarily
    genuine MediaPipe detection coverage.
    """

    return np.any(
        np.abs(features) > EPSILON,
        axis=1,
    )


def coverage_percent(
    presence: np.ndarray,
) -> float:
    """Calculate percentage of nonzero time steps."""

    return round(
        float(presence.mean() * 100),
        2,
    )


def longest_missing_run(
    presence: np.ndarray,
) -> int:
    """Find the longest consecutive missing sequence."""

    longest = 0
    current = 0

    for detected in presence:

        if not detected:

            current += 1
            longest = max(longest, current)

        else:

            current = 0

    return longest


# ==========================================================
# 4. Quality classification
# ==========================================================

def classify_quality(
    hand_coverage: float,
) -> str:
    """
    Exploratory hand-feature quality categories.

    These categories are diagnostic and are not final
    scientifically validated exclusion criteria.
    """

    if hand_coverage == 0:
        return "no_hands"

    if hand_coverage < 25:
        return "very_low"

    if hand_coverage < 50:
        return "low"

    if hand_coverage < 75:
        return "moderate"

    if hand_coverage < 90:
        return "good"

    return "excellent"


# ==========================================================
# 5. Analyse an individual video
# ==========================================================

def analyse_video(
    rel_path: str,
    class_name: str,
    landmark_dir: Path,
) -> dict:

    feature_path = (
        landmark_dir
        / Path(rel_path).with_suffix(".npy")
    )

    result = {
        "rel_path": rel_path,
        "class_name": class_name,
        "feature_path": str(feature_path),

        "status": "unknown",
        "quality": "not_assessed",

        "frames": 0,
        "features": 0,

        "pose_frames": 0,
        "face_frames": 0,
        "left_hand_frames": 0,
        "right_hand_frames": 0,
        "any_hand_frames": 0,
        "both_hands_frames": 0,

        "pose_coverage": np.nan,
        "face_coverage": np.nan,
        "left_hand_coverage": np.nan,
        "right_hand_coverage": np.nan,
        "any_hand_coverage": np.nan,
        "both_hands_coverage": np.nan,

        "longest_hand_missing_run": np.nan,

        "error": "",
    }

    # ------------------------------------------------------
    # Check feature file existence
    # ------------------------------------------------------

    if not feature_path.is_file():

        result["status"] = "missing_file"

        result["error"] = (
            f"Feature file not found: {feature_path}"
        )

        return result

    try:

        # Load NumPy feature array safely.
        arr = np.load(
            feature_path,
            allow_pickle=False,
        )

        # --------------------------------------------------
        # Validate feature dimensions
        # --------------------------------------------------

        if arr.ndim != 2:

            result["status"] = "invalid_shape"

            result["error"] = (
                f"Expected 2 dimensions, got {arr.ndim}"
            )

            return result

        result["frames"] = int(arr.shape[0])
        result["features"] = int(arr.shape[1])

        expected_shape = (
            TARGET_FRAMES,
            EXPECTED_FEATURES,
        )

        if arr.shape != expected_shape:

            result["status"] = "invalid_shape"

            result["error"] = (
                f"Expected {expected_shape}, "
                f"got {arr.shape}"
            )

            return result

        # --------------------------------------------------
        # Validate numerical values
        # --------------------------------------------------

        if not np.issubdtype(
            arr.dtype,
            np.floating,
        ):

            result["status"] = "invalid_dtype"

            result["error"] = (
                f"Unexpected feature dtype: {arr.dtype}"
            )

            return result

        if not np.isfinite(arr).all():

            result["status"] = "non_finite"

            result["error"] = (
                "Array contains NaN or infinite values."
            )

            return result

        # --------------------------------------------------
        # Separate landmark modalities
        # --------------------------------------------------

        pose = arr[:, POSE_SLICE]

        face = arr[:, FACE_SLICE]

        left_hand = arr[:, LEFT_HAND_SLICE]

        right_hand = arr[:, RIGHT_HAND_SLICE]

        # --------------------------------------------------
        # Calculate modality presence
        # --------------------------------------------------

        pose_present = modality_presence(pose)

        face_present = modality_presence(face)

        left_present = modality_presence(left_hand)

        right_present = modality_presence(right_hand)

        any_hand_present = (
            left_present | right_present
        )

        both_hands_present = (
            left_present & right_present
        )

        # --------------------------------------------------
        # Count nonzero time steps
        # --------------------------------------------------

        result["pose_frames"] = int(
            pose_present.sum()
        )

        result["face_frames"] = int(
            face_present.sum()
        )

        result["left_hand_frames"] = int(
            left_present.sum()
        )

        result["right_hand_frames"] = int(
            right_present.sum()
        )

        result["any_hand_frames"] = int(
            any_hand_present.sum()
        )

        result["both_hands_frames"] = int(
            both_hands_present.sum()
        )

        # --------------------------------------------------
        # Calculate modality coverage
        # --------------------------------------------------

        result["pose_coverage"] = coverage_percent(
            pose_present
        )

        result["face_coverage"] = coverage_percent(
            face_present
        )

        result["left_hand_coverage"] = coverage_percent(
            left_present
        )

        result["right_hand_coverage"] = coverage_percent(
            right_present
        )

        result["any_hand_coverage"] = coverage_percent(
            any_hand_present
        )

        result["both_hands_coverage"] = coverage_percent(
            both_hands_present
        )

        # --------------------------------------------------
        # Calculate longest missing hand sequence
        # --------------------------------------------------

        result["longest_hand_missing_run"] = (
            longest_missing_run(any_hand_present)
        )

        # --------------------------------------------------
        # Assign quality category
        # --------------------------------------------------

        result["quality"] = classify_quality(
            result["any_hand_coverage"]
        )

        result["status"] = "ok"

    except Exception as exc:

        result["status"] = "unreadable"
        result["error"] = str(exc)

    return result


# ==========================================================
# 6. Class-level quality analysis
# ==========================================================

def build_class_summary(
    report: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for class_name, group in report.groupby(
        "class_name",
        dropna=False,
    ):

        valid = group[
            group["status"] == "ok"
        ]

        row = {
            "class_name": class_name,

            "total_videos": len(group),

            "readable_videos": len(valid),

            "integrity_failures": (
                len(group) - len(valid)
            ),
        }

        # Count samples in each quality category.
        for category in QUALITY_CATEGORIES:

            row[category] = int(
                (valid["quality"] == category).sum()
            )

        row.update({

            "mean_hand_coverage": round(
                valid["any_hand_coverage"].mean(),
                2,
            ),

            "median_hand_coverage": round(
                valid["any_hand_coverage"].median(),
                2,
            ),

            "mean_left_hand_coverage": round(
                valid["left_hand_coverage"].mean(),
                2,
            ),

            "mean_right_hand_coverage": round(
                valid["right_hand_coverage"].mean(),
                2,
            ),

            "mean_pose_coverage": round(
                valid["pose_coverage"].mean(),
                2,
            ),

            "mean_face_coverage": round(
                valid["face_coverage"].mean(),
                2,
            ),

            "videos_at_least_50_percent": int(
                (
                    valid["any_hand_coverage"] >= 50
                ).sum()
            ),

            "videos_at_least_75_percent": int(
                (
                    valid["any_hand_coverage"] >= 75
                ).sum()
            ),

            "videos_at_least_90_percent": int(
                (
                    valid["any_hand_coverage"] >= 90
                ).sum()
            ),
        })

        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        "mean_hand_coverage",
        ascending=True,
        na_position="first",
    )


# ==========================================================
# 7. Quality threshold analysis
# ==========================================================

def build_threshold_summary(
    report: pd.DataFrame,
) -> pd.DataFrame:

    thresholds = [
        0,
        10,
        25,
        50,
        75,
        90,
        100,
    ]

    valid = report[
        report["status"] == "ok"
    ]

    total_videos = len(report)

    total_classes = (
        report["class_name"].nunique()
    )

    rows = []

    for threshold in thresholds:

        if threshold == 0:

            # Require at least one nonzero hand time step.
            selected = valid[
                valid["any_hand_coverage"] > 0
            ]

            threshold_label = ">0"

        else:

            selected = valid[
                valid["any_hand_coverage"] >= threshold
            ]

            threshold_label = f">={threshold}"

        retained_classes = (
            selected["class_name"].nunique()
        )

        class_counts = selected.groupby(
            "class_name"
        ).size()

        rows.append({

            "minimum_hand_coverage_percent": (
                threshold_label
            ),

            "retained_videos": len(selected),

            "excluded_videos": (
                total_videos - len(selected)
            ),

            "retained_percent": round(
                len(selected) / total_videos * 100,
                2,
            ),

            "retained_classes": retained_classes,

            "lost_classes": (
                total_classes - retained_classes
            ),

            "classes_with_1_video": int(
                (class_counts == 1).sum()
            ),

            "classes_with_2_videos": int(
                (class_counts == 2).sum()
            ),

            "classes_with_at_least_3_videos": int(
                (class_counts >= 3).sum()
            ),

            "classes_with_at_least_5_videos": int(
                (class_counts >= 5).sum()
            ),

            "classes_with_at_least_10_videos": int(
                (class_counts >= 10).sum()
            ),
        })

    return pd.DataFrame(rows)


# ==========================================================
# 8. Dataset-level summary
# ==========================================================

def build_dataset_summary(
    report: pd.DataFrame,
) -> dict:

    valid = report[
        report["status"] == "ok"
    ]

    modalities = [
        "pose_coverage",
        "face_coverage",
        "left_hand_coverage",
        "right_hand_coverage",
        "any_hand_coverage",
        "both_hands_coverage",
    ]

    modality_statistics = {}

    for modality in modalities:

        values = valid[modality].dropna()

        modality_statistics[modality] = {

            "mean": (
                round(float(values.mean()), 2)
                if len(values)
                else None
            ),

            "median": (
                round(float(values.median()), 2)
                if len(values)
                else None
            ),

            "minimum": (
                round(float(values.min()), 2)
                if len(values)
                else None
            ),

            "maximum": (
                round(float(values.max()), 2)
                if len(values)
                else None
            ),

            "standard_deviation": (
                round(float(values.std(ddof=0)), 2)
                if len(values)
                else None
            ),

            "zero_coverage_videos": int(
                (values == 0).sum()
            ),

            "full_coverage_videos": int(
                (values == 100).sum()
            ),
        }

    valid_hand_samples = valid[
        valid["any_hand_coverage"] > 0
    ]

    return {

        "total_videos": int(len(report)),

        "total_classes": int(
            report["class_name"].nunique()
        ),

        "readable_feature_files": int(
            len(valid)
        ),

        "integrity_failures": int(
            len(report) - len(valid)
        ),

        "videos_with_hand_features": int(
            len(valid_hand_samples)
        ),

        "videos_without_hand_features": int(
            (valid["any_hand_coverage"] == 0).sum()
        ),

        "valid_hand_coverage_percent": round(
            len(valid_hand_samples) / len(report) * 100,
            2,
        ),

        "status_counts": {
            str(k): int(v)
            for k, v in
            report["status"].value_counts().items()
        },

        "quality_counts": {
            str(k): int(v)
            for k, v in
            report["quality"].value_counts().items()
        },

        "modality_statistics": (
            modality_statistics
        ),

        "quality_measure": (
            "Nonzero saved feature coverage; "
            "not original detector presence."
        ),
    }


# ==========================================================
# 9. Main execution
# ==========================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Detailed SSL400 landmark quality analysis."
        )
    )

    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=DEFAULT_AUDIT_CSV,
        help="Path to the dataset audit CSV.",
    )

    parser.add_argument(
        "--landmark-dir",
        type=Path,
        default=DEFAULT_LANDMARK_DIR,
        help="Directory containing extracted NumPy features.",
    )

    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for quality analysis reports.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------
    # Validate landmark directory
    # ------------------------------------------------------

    if not args.landmark_dir.is_dir():

        raise FileNotFoundError(
            f"Landmark directory not found: "
            f"{args.landmark_dir}"
        )

    # ------------------------------------------------------
    # Read and validate audit CSV
    # ------------------------------------------------------

    audit = load_audit_csv(
        args.audit_csv
    )

    # ------------------------------------------------------
    # Create output directory
    # ------------------------------------------------------

    args.report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n=== LANDMARK QUALITY ANALYSIS ===")

    print("Audit CSV:", args.audit_csv)

    print(
        "Landmark directory:",
        args.landmark_dir,
    )

    print(
        "Total videos:",
        len(audit),
    )

    print(
        "Total classes:",
        audit["class_name"].nunique(),
    )

    print(
        "Expected feature shape:",
        (TARGET_FRAMES, EXPECTED_FEATURES),
    )

    print(
        "CSV validation: PASSED"
    )

    # ------------------------------------------------------
    # Analyse all videos
    # ------------------------------------------------------

    results = []

    for row in tqdm(
        audit.itertuples(index=False),
        total=len(audit),
        desc="Analysing landmarks",
    ):

        result = analyse_video(
            rel_path=str(row.rel_path),
            class_name=str(row.class_name),
            landmark_dir=args.landmark_dir,
        )

        results.append(result)

    report = pd.DataFrame(results)

    # ------------------------------------------------------
    # Generate summaries
    # ------------------------------------------------------

    class_summary = build_class_summary(
        report
    )

    threshold_summary = build_threshold_summary(
        report
    )

    dataset_summary = build_dataset_summary(
        report
    )

    # ------------------------------------------------------
    # Identify low-quality samples
    # ------------------------------------------------------

    low_quality = report[
        (report["status"] != "ok")
        |
        (report["any_hand_coverage"] < 50)
    ].copy()

    no_hands = report[
        report["quality"] == "no_hands"
    ].copy()

    integrity_failures = report[
        report["status"] != "ok"
    ].copy()

    # ------------------------------------------------------
    # Save detailed reports
    # ------------------------------------------------------

    report.to_csv(
        args.report_dir / "video_quality.csv",
        index=False,
    )

    class_summary.to_csv(
        args.report_dir / "class_quality.csv",
        index=False,
    )

    threshold_summary.to_csv(
        args.report_dir / "threshold_summary.csv",
        index=False,
    )

    low_quality.to_csv(
        args.report_dir / "low_quality_videos.csv",
        index=False,
    )

    no_hands.to_csv(
        args.report_dir / "no_hand_videos.csv",
        index=False,
    )

    integrity_failures.to_csv(
        args.report_dir / "integrity_failures.csv",
        index=False,
    )

    # ------------------------------------------------------
    # Save dataset summary JSON
    # ------------------------------------------------------

    summary_path = (
        args.report_dir
        / "dataset_quality_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            dataset_summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------
    # Display feature integrity results
    # ------------------------------------------------------

    print("\n=== FEATURE INTEGRITY ===")

    print(
        report["status"]
        .value_counts()
        .to_string()
    )

    # ------------------------------------------------------
    # Display hand quality distribution
    # ------------------------------------------------------

    print("\n=== HAND QUALITY DISTRIBUTION ===")

    quality_counts = (
        report["quality"]
        .value_counts()
        .reindex(
            QUALITY_CATEGORIES + ["not_assessed"],
            fill_value=0,
        )
    )

    print(quality_counts.to_string())

    # ------------------------------------------------------
    # Display modality coverage
    # ------------------------------------------------------

    print("\n=== MODALITY COVERAGE ===")

    for modality, stats in (
        dataset_summary["modality_statistics"].items()
    ):

        print(
            f"{modality:25s} "
            f"Mean: {stats['mean']}% | "
            f"Median: {stats['median']}% | "
            f"Zero coverage: "
            f"{stats['zero_coverage_videos']}"
        )

    # ------------------------------------------------------
    # Display threshold analysis
    # ------------------------------------------------------

    print("\n=== QUALITY THRESHOLD ANALYSIS ===")

    print(
        threshold_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------
    # Display lowest-quality classes
    # ------------------------------------------------------

    print("\n=== 15 LOWEST-COVERAGE CLASSES ===")

    print(
        class_summary[
            [
                "class_name",
                "total_videos",
                "no_hands",
                "mean_hand_coverage",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    # ------------------------------------------------------
    # Final summary
    # ------------------------------------------------------

    print("\n=== FINAL SUMMARY ===")

    print(
        "Total videos:",
        len(report),
    )

    print(
        "Total classes:",
        report["class_name"].nunique(),
    )

    print(
        "Videos with hand features:",
        dataset_summary["videos_with_hand_features"],
    )

    print(
        "Videos without hands:",
        len(no_hands),
    )

    print(
        "Low-quality or invalid videos:",
        len(low_quality),
    )

    print(
        "Integrity failures:",
        len(integrity_failures),
    )

    print(
        "\nReports saved to:",
        args.report_dir,
    )

    print(
        "\nAnalysis completed successfully."
    )


if __name__ == "__main__":
    main()
