"""Turn a downloaded Kaggle CSV into data/network_dataset.csv, then retrain.

Usage:  python machine_learning/prepare_kaggle.py path/to/file.csv
"""
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
FEATURES = {
    "latency": ["latency", "delay", "rtt"],
    "packet_loss": ["packetloss", "lossrate", "loss"],
    "jitter": ["jitter"],
    "throughput": ["throughput"],
}
LABELS = ["networkstatus", "anomaly", "label", "status", "class"]
VALUES = {
    "stable": "Stable", "normal": "Stable", "0": "Stable",
    "degrading": "Degrading",
    "critical": "Critical", "anomaly": "Critical", "1": "Critical",
}


def clean(name):
    return re.sub(r"[^a-z]", "", str(name).lower())


def find(columns, words, what):
    for word in words:
        hits = [c for c in columns if word in clean(c)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            sys.exit(f"More than one column could be '{what}': {hits}")
    sys.exit(f"No column found for '{what}'. Columns are: {list(columns)}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)

    raw = pd.read_csv(sys.argv[1])
    out = pd.DataFrame()

    for feature, words in FEATURES.items():
        column = find(raw.columns, words, feature)
        out[feature] = pd.to_numeric(raw[column], errors="coerce")
        print(f"{feature:12} <- {column}")

    label = find(raw.columns, LABELS, "label")
    values = raw[label].map(
        lambda v: str(int(v)) if isinstance(v, (int, float, bool)) and v == v
        else str(v).strip().lower()
    )
    values = values.where(raw[label].notna())
    unknown = sorted(set(values.dropna()) - set(VALUES))
    if unknown:
        sys.exit(f"Unknown values in label column '{label}': {unknown[:10]}")
    out["network_status"] = values.map(VALUES)
    print(f"{'label':12} <- {label}")

    before = len(out)
    out = out.dropna()
    print(f"Rows kept: {len(out)} of {before}")
    print(out.describe().round(3))
    print(out["network_status"].value_counts())
    print("Check units: latency/jitter in ms, packet_loss in %, throughput in Mbps.")

    if out["network_status"].nunique() < 2 or out["network_status"].value_counts().min() < 2:
        sys.exit("Need at least two classes with two rows each.")

    out.to_csv(PROJECT / "data" / "network_dataset.csv", index=False)
    (PROJECT / "data" / "source.txt").write_text(f"Kaggle file: {Path(sys.argv[1]).name}\n")
    subprocess.run(
        [sys.executable, str(PROJECT / "machine_learning" / "train_models.py")],
        check=True,
    )


if __name__ == "__main__":
    main()
