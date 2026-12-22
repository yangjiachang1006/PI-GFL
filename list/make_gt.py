"""Convert UCF or XD intervals into frame labels in paired test CSV order."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np


def read_intervals(path, dataset):
    intervals = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if not fields:
            continue
        key = fields[0].removesuffix(".mp4")
        values = fields[2:] if dataset == "ucf" else fields[1:]
        if len(values) % 2:
            raise ValueError(f"Unpaired frame index for {key}")
        pairs = intervals.setdefault(key, [])
        for start, end in zip(values[::2], values[1::2]):
            start, end = int(start), int(end)
            if (start, end) == (-1, -1):
                continue
            if start < 0 or end < start:
                raise ValueError(f"Invalid interval for {key}: {start}, {end}")
            pairs.append((start, end))
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ucf", "xd"])
    parser.add_argument("--test-list", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ucf = args.dataset == "ucf"
    manifest = args.test_list or Path(f"list/{args.dataset}_test.csv")
    source = args.annotations or Path("list/Temporal_Anomaly_Annotation.txt" if ucf else "list/annotations.txt")
    output = args.output or Path("list/gt_ucf.npy" if ucf else "list/gt.npy")
    intervals = read_intervals(source, args.dataset)
    labels = []
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = Path(row["path_clip"])
            key = re.sub(r"__\d+$", "", path.stem)
            features = np.load(path, mmap_mode="r")
            frames = np.zeros(len(features) * 16, dtype=np.float32)
            if row["label"] != ("Normal" if ucf else "A"):
                if not intervals.get(key):
                    raise ValueError(f"Missing anomaly annotation for {key}")
                for start, end in intervals[key]:
                    frames[start:end] = 1
            labels.append(frames)
    if not labels:
        parser.error(f"Empty test list: {manifest}")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, np.concatenate(labels))
    print(f"Wrote frame labels for {len(labels)} videos to {output}")


if __name__ == "__main__":
    main()
