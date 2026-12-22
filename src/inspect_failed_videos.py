
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

COVERAGE_CSV = ROOT / "results/extraction_coverage.csv"
AUDIT_CSV = ROOT / "results/ssl400_audit_clean.csv"

# Load existing reports
coverage = pd.read_csv(COVERAGE_CSV)
audit = pd.read_csv(AUDIT_CSV)

# Identify videos without hand landmarks
failed = coverage[
    coverage["status"] == "no_hands"
].copy()

# Count affected classes
failed_counts = failed.groupby("class_name").size()
total_counts = coverage.groupby("class_name").size()

class_report = pd.DataFrame({
    "total_videos": total_counts,
    "failed_videos": failed_counts
}).fillna(0).astype(int)

class_report["valid_videos"] = (
    class_report["total_videos"]
    - class_report["failed_videos"]
)

class_report["failure_percent"] = (
    class_report["failed_videos"]
    / class_report["total_videos"] * 100
).round(2)

affected = class_report[
    class_report["failed_videos"] > 0
].sort_values(
    "failure_percent",
    ascending=False
)

print("\n=== FAILED VIDEO ANALYSIS ===")

print("Total failed videos:", len(failed))
print("Affected classes:", len(affected))

print("\n=== AFFECTED SIGN CLASSES ===")
print(affected.to_string())

print("\n=== CLASSES WITH NO VALID VIDEOS ===")

empty_classes = class_report[
    class_report["valid_videos"] == 0
]

print(empty_classes.to_string())

# Create a retry manifest using original audit metadata
retry = audit[
    audit["rel_path"].isin(failed["rel_path"])
].copy()

# Save reports
failed.to_csv(
    ROOT / "results/failed_videos.csv",
    index=False
)

affected.to_csv(
    ROOT / "results/failed_class_summary.csv"
)

retry.to_csv(
    ROOT / "results/ssl400_retry_audit.csv",
    index=False
)

print("\nVideos available for retry:", len(retry))
print("\nReports saved successfully.")
