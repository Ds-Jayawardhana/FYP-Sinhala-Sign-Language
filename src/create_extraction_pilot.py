
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


# ==========================================================
# 1. Project configuration
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_AUDIT_CSV = (
    PROJECT_ROOT
    / "results"
    / "ssl400_audit_clean.csv"
)

DEFAULT_QUALITY_CSV = (
    PROJECT_ROOT
    / "results"
    / "landmark_quality"
    / "ssl400"
    / "video_quality.csv"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "preprocessing_experiments"
)

DEFAULT_SEED = 42

PILOT_QUOTAS = {
    "no_hands": 48,
    "very_low": 32,
    "low": 30,
    "moderate": 30,
    "good": 30,
    "excellent": 30,
}

# Prioritise examples from difficult sign classes.
PRIORITY_CLASSES = [
    "Book",
    "Wrong",
    "Again",
    "Knock",
    "Want",
    "Eat",
    "Fever",
    "Meet",
    "Cry",
    "Day",
]

MAX_PRIORITY_PER_CLASS = 2


# ==========================================================
# 2. Load and validate CSV files
# ==========================================================

def load_csv(
    path: Path,
    required_columns: set[str],
) -> pd.DataFrame:

    if not path.is_file():
        raise FileNotFoundError(
            f"CSV file not found: {path}"
        )

    # Preserve legitimate textual sign labels.
    df = pd.read_csv(
        path,
        keep_default_na=False,
        dtype={
            "rel_path": str,
            "class_name": str,
        },
    )

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{path.name} is missing columns: "
            f"{missing_columns}"
        )

    if df.empty:
        raise ValueError(
            f"CSV file is empty: {path}"
        )

    missing_mask = (
        df["rel_path"].isna()
        | df["class_name"].isna()
        | df["rel_path"].str.strip().eq("")
        | df["class_name"].str.strip().eq("")
    )

    if missing_mask.any():

        print(
            df.loc[
                missing_mask,
                ["rel_path", "class_name"],
            ].to_string(index=False)
        )

        raise ValueError(
            f"Missing paths or labels in {path.name}"
        )

    if df["rel_path"].duplicated().any():

        raise ValueError(
            f"Duplicate video paths in {path.name}"
        )

    return df


# ==========================================================
# 3. Select samples from a quality category
# ==========================================================

def sample_category(
    candidates: pd.DataFrame,
    category: str,
    quota: int,
    seed: int,
) -> pd.DataFrame:

    candidates = candidates.sort_values(
        "rel_path"
    ).reset_index(drop=True)

    if len(candidates) < quota:

        raise ValueError(
            f"Category '{category}' requires "
            f"{quota} videos, but only "
            f"{len(candidates)} are available."
        )

    # Keep every video when the quota matches availability.
    if len(candidates) == quota:

        selected = candidates.copy()

        selected["selection_reason"] = (
            "all_category_samples"
        )

        return selected

    selected_parts = []
    selected_paths = set()

    # ------------------------------------------------------
    # Prioritise difficult sign classes
    # ------------------------------------------------------

    if category in {"very_low", "low"}:

        for class_index, class_name in enumerate(
            PRIORITY_CLASSES
        ):

            remaining_slots = (
                quota - len(selected_paths)
            )

            if remaining_slots <= 0:
                break

            class_candidates = candidates[
                (candidates["class_name"] == class_name)
                &
                (
                    ~candidates["rel_path"].isin(
                        selected_paths
                    )
                )
            ]

            sample_count = min(
                MAX_PRIORITY_PER_CLASS,
                len(class_candidates),
                remaining_slots,
            )

            if sample_count == 0:
                continue

            priority_sample = class_candidates.sample(
                n=sample_count,
                random_state=seed + class_index,
                replace=False,
            ).copy()

            priority_sample["selection_reason"] = (
                "priority_difficult_class"
            )

            selected_parts.append(
                priority_sample
            )

            selected_paths.update(
                priority_sample["rel_path"]
            )

    # ------------------------------------------------------
    # Fill remaining slots using reproducible sampling
    # ------------------------------------------------------

    remaining_slots = (
        quota - len(selected_paths)
    )

    if remaining_slots > 0:

        remaining_candidates = candidates[
            ~candidates["rel_path"].isin(
                selected_paths
            )
        ]

        random_sample = remaining_candidates.sample(
            n=remaining_slots,
            random_state=seed + 1000,
            replace=False,
        ).copy()

        random_sample["selection_reason"] = (
            "quality_stratified_random"
        )

        selected_parts.append(
            random_sample
        )

    selected = pd.concat(
        selected_parts,
        ignore_index=True,
    )

    if len(selected) != quota:

        raise RuntimeError(
            f"Incorrect sample count for {category}"
        )

    if selected["rel_path"].duplicated().any():

        raise RuntimeError(
            f"Duplicate samples selected in {category}"
        )

    return selected


# ==========================================================
# 4. Build the pilot dataset
# ==========================================================

def build_pilot(
    quality: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:

    valid = quality[
        quality["status"] == "ok"
    ].copy()

    valid["any_hand_coverage"] = pd.to_numeric(
        valid["any_hand_coverage"],
        errors="raise",
    )

    if (
        valid["any_hand_coverage"].isna().any()
        or not valid["any_hand_coverage"].between(
            0, 100
        ).all()
    ):

        raise ValueError(
            "Invalid hand coverage values."
        )

    selected_parts = []

    print("\n=== PILOT SAMPLING ===")

    for category_index, (
        category,
        quota,
    ) in enumerate(PILOT_QUOTAS.items()):

        candidates = valid[
            valid["quality"] == category
        ]

        selected = sample_category(
            candidates=candidates,
            category=category,
            quota=quota,
            seed=seed + category_index * 100,
        )

        selected_parts.append(
            selected
        )

        print(
            f"{category:12s} | "
            f"Available: {len(candidates):4d} | "
            f"Selected: {len(selected):3d}"
        )

    pilot = pd.concat(
        selected_parts,
        ignore_index=True,
    )

    expected_size = sum(
        PILOT_QUOTAS.values()
    )

    if len(pilot) != expected_size:

        raise RuntimeError(
            f"Expected {expected_size} samples, "
            f"but selected {len(pilot)}."
        )

    if pilot["rel_path"].duplicated().any():

        raise RuntimeError(
            "Pilot contains duplicate videos."
        )

    # Reproducibly shuffle the final processing order.
    pilot = pilot.sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)

    pilot.insert(
        0,
        "pilot_id",
        [
            f"PILOT_{index:04d}"
            for index in range(
                1, len(pilot) + 1
            )
        ],
    )

    return pilot


# ==========================================================
# 5. Generate pilot summary reports
# ==========================================================

def build_summary(
    pilot: pd.DataFrame,
    seed: int,
) -> dict:

    quality_counts = {
        category: int(
            (pilot["quality"] == category).sum()
        )
        for category in PILOT_QUOTAS
    }

    class_counts = {
        str(class_name): int(count)
        for class_name, count in
        pilot["class_name"].value_counts().items()
    }

    priority_class_counts = {
        class_name: int(
            (
                pilot["class_name"] == class_name
            ).sum()
        )
        for class_name in PRIORITY_CLASSES
    }

    return {
        "random_seed": seed,

        "total_pilot_videos": int(
            len(pilot)
        ),

        "total_pilot_classes": int(
            pilot["class_name"].nunique()
        ),

        "unique_video_paths": int(
            pilot["rel_path"].nunique()
        ),

        "quality_quotas": PILOT_QUOTAS,

        "quality_counts": quality_counts,

        "mean_original_hand_coverage": round(
            float(
                pilot["any_hand_coverage"].mean()
            ),
            2,
        ),

        "median_original_hand_coverage": round(
            float(
                pilot["any_hand_coverage"].median()
            ),
            2,
        ),

        "priority_classes": PRIORITY_CLASSES,

        "priority_class_counts": (
            priority_class_counts
        ),

        "class_counts": class_counts,

        "selection_reason_counts": {
            str(k): int(v)
            for k, v in
            pilot["selection_reason"]
            .value_counts().items()
        },

        "sampling_strategy": (
            "Quality-stratified diagnostic sampling "
            "with priority difficult-class examples."
        ),

        "intended_use": (
            "Preprocessing development and comparison. "
            "Not an independent held-out test dataset."
        ),
    }


# ==========================================================
# 6. Main execution
# ==========================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Create a reproducible SSL400 "
            "landmark extraction pilot."
        )
    )

    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=DEFAULT_AUDIT_CSV,
    )

    parser.add_argument(
        "--quality-csv",
        type=Path,
        default=DEFAULT_QUALITY_CSV,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    args = parser.parse_args()

    # ------------------------------------------------------
    # Load original dataset metadata
    # ------------------------------------------------------

    audit = load_csv(
        args.audit_csv,
        required_columns={
            "rel_path",
            "class_name",
        },
    )

    # ------------------------------------------------------
    # Load landmark quality analysis
    # ------------------------------------------------------

    quality = load_csv(
        args.quality_csv,
        required_columns={
            "rel_path",
            "class_name",
            "status",
            "quality",
            "any_hand_coverage",
        },
    )

    # ------------------------------------------------------
    # Confirm both reports describe the same dataset
    # ------------------------------------------------------

    audit_paths = set(
        audit["rel_path"]
    )

    quality_paths = set(
        quality["rel_path"]
    )

    if audit_paths != quality_paths:

        raise ValueError(
            "Audit and quality CSV files contain "
            "different video paths."
        )

    audit_labels = audit.set_index(
        "rel_path"
    )["class_name"]

    quality_labels = quality.set_index(
        "rel_path"
    )["class_name"]

    aligned_quality_labels = (
        quality_labels.reindex(
            audit_labels.index
        )
    )

    if not audit_labels.eq(
        aligned_quality_labels
    ).all():

        raise ValueError(
            "Class labels do not match between "
            "the audit and quality CSV files."
        )

    print("\n=== SSL400 EXTRACTION PILOT ===")

    print("Audit CSV:", args.audit_csv)
    print("Quality CSV:", args.quality_csv)
    print("Original videos:", len(audit))

    print(
        "Original classes:",
        audit["class_name"].nunique(),
    )

    print("Random seed:", args.seed)
    print("Metadata validation: PASSED")

    # ------------------------------------------------------
    # Create pilot
    # ------------------------------------------------------

    pilot = build_pilot(
        quality=quality,
        seed=args.seed,
    )

    # ------------------------------------------------------
    # Create extraction-compatible audit CSV
    # ------------------------------------------------------

    pilot_audit = pilot[
        ["rel_path"]
    ].merge(
        audit,
        on="rel_path",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(pilot_audit) != len(pilot):

        raise RuntimeError(
            "Pilot audit row count does not match."
        )

    # ------------------------------------------------------
    # Create class-level summary
    # ------------------------------------------------------

    class_summary = (
        pilot.groupby("class_name")
        .agg(
            total_videos=(
                "rel_path", "size"
            ),
            mean_original_hand_coverage=(
                "any_hand_coverage", "mean"
            ),
        )
        .reset_index()
    )

    class_summary[
        "mean_original_hand_coverage"
    ] = class_summary[
        "mean_original_hand_coverage"
    ].round(2)

    class_summary = class_summary.sort_values(
        ["total_videos", "class_name"],
        ascending=[False, True],
    )

    # ------------------------------------------------------
    # Generate quality category summary
    # ------------------------------------------------------

    quality_summary = (
        pilot.groupby("quality")
        .agg(
            selected_videos=(
                "rel_path", "size"
            ),
            represented_classes=(
                "class_name", "nunique"
            ),
            mean_original_hand_coverage=(
                "any_hand_coverage", "mean"
            ),
        )
        .reindex(list(PILOT_QUOTAS))
        .reset_index()
    )

    quality_summary[
        "mean_original_hand_coverage"
    ] = quality_summary[
        "mean_original_hand_coverage"
    ].round(2)

    # ------------------------------------------------------
    # Save all reports
    # ------------------------------------------------------

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pilot.to_csv(
        args.output_dir
        / "pilot_manifest.csv",
        index=False,
    )

    pilot_audit.to_csv(
        args.output_dir
        / "pilot_audit.csv",
        index=False,
    )

    class_summary.to_csv(
        args.output_dir
        / "pilot_class_summary.csv",
        index=False,
    )

    quality_summary.to_csv(
        args.output_dir
        / "pilot_quality_summary.csv",
        index=False,
    )

    summary = build_summary(
        pilot=pilot,
        seed=args.seed,
    )

    summary_path = (
        args.output_dir
        / "pilot_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------
    # Display results
    # ------------------------------------------------------

    print("\n=== PILOT QUALITY SUMMARY ===")

    print(
        quality_summary.to_string(
            index=False
        )
    )

    print("\n=== PRIORITY CLASS REPRESENTATION ===")

    for class_name, count in (
        summary["priority_class_counts"].items()
    ):

        print(
            f"{class_name:15s}: {count}"
        )

    print("\n=== FINAL PILOT SUMMARY ===")

    print(
        "Total pilot videos:",
        len(pilot),
    )

    print(
        "Unique video paths:",
        pilot["rel_path"].nunique(),
    )

    print(
        "Represented classes:",
        pilot["class_name"].nunique(),
    )

    print(
        "Mean original hand coverage:",
        summary["mean_original_hand_coverage"],
        "%",
    )

    print(
        "Duplicate videos:",
        pilot["rel_path"].duplicated().sum(),
    )

    print(
        "Random seed:",
        args.seed,
    )

    print(
        "\nReports saved to:",
        args.output_dir,
    )

    print(
        "\nPilot dataset created successfully."
    )


if __name__ == "__main__":
    main()
