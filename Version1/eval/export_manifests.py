"""Export the per-sample metadata of every cached dataset as CSV (no pixels).

The face crops in private/cache/*.npz stay local (no face images in the repo).
This writes only their metadata (dataset, pseudonymised person, attack kind,
lighting, source video or file, split, frame time, face width), so the exact
calibration and test samples can be checked against a rebuilt cache.

    python eval/export_manifests.py [--cache private/cache] [--out results/raw/dataset_manifests]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=ROOT / "private" / "cache")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "raw" / "dataset_manifests")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for npz_path in sorted(args.cache.glob("*.npz")):
        with np.load(npz_path, allow_pickle=True) as data:
            rows = [json.loads(str(m)) for m in data["meta"]]
        columns = ["index"] + sorted({key for row in rows for key in row})
        out_path = (args.out / f"{npz_path.stem}.csv").resolve()
        with open(out_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for index, row in enumerate(rows):
                writer.writerow({"index": index, **row})
        print(f"{out_path.relative_to(ROOT)}: {len(rows)} samples")


if __name__ == "__main__":
    main()
