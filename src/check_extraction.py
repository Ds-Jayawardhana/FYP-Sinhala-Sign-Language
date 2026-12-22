
from pathlib import Path

import numpy as np
import pandas as pd


# Locate the project root
ROOT = Path(__file__).resolve().parent.parent

AUDIT_CSV = ROOT / "results/ssl400_audit_clean.csv"
LANDMARK_DIR = ROOT / "data/landmarks/ssl400"

EXPECTED_SHAPE = (32, 1662)


def check_extraction():

    # Load the original video inventory
    df = pd.read_csv(AUDIT_CSV)

    records = []

    for row in df.itertuples(index=False):

        # Find the expected landmark file
        feature_path = (
            LANDMARK_DIR
            / Path(row.rel_path).with_suffix(".npy")
        )

        status = "missing"
        shape = ""
        hand_ratio = None

        if feature_path.exists():

            try:
                arr = np.load(
                    feature_path,
                    allow_pickle=False
                )

                shape = str(arr.shape)

                if arr.shape != EXPECTED_SHAPE:
                    status = "invalid_shape"

                elif not np.isfinite(arr).all():
                    status = "invalid_values"

                else:
                    # Last 126 columns contain both hands
                    hands = arr[:, -126:]

                    hand_ratio = float(
                        np.any(
                            hands != 0,
                            axis=1
                        ).mean()
                    )

                    if hand_ratio == 0:
                        status = "no_hands"
                    else:
                        status = "valid"

            except Exception:
                status = "unreadable"

        records.append({
            "rel_path": row.rel_path,
            "class_name": row.class_name,
            "feature_path": str(feature_path),
            "shape": shape,
            "hand_ratio": hand_ratio,
            "status": status
        })

    report = pd.DataFrame(records)

    print("\n=== EXTRACTION COVERAGE ===")
    print("Expected videos:", len(report))
    print(report["status"].value_counts())

    valid = report["status"].eq("valid").sum()

    coverage = (
        valid / len(report) * 100
        if len(report) else 0
    )

    print(f"\nValid coverage: {coverage:.2f}%")

    output = ROOT / "results/extraction_coverage.csv"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(output, index=False)

    print("Report saved to:", output)


if __name__ == "__main__":
    check_extraction()
