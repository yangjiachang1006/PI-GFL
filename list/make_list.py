"""Build paired manifests, adapted from the two VadCLIP make_list scripts."""
import argparse
import csv
from pathlib import Path
import re


def ucf_files(args):
    split = args.split_file or Path("list") / f"Anomaly_{args.split.title()}.txt"
    for line in split.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        video = Path(line.strip().replace("\\", "/"))
        if video.is_absolute() or ".." in video.parts or len(video.parts) != 2:
            raise ValueError(f"Expected Class/video.mp4 in {split}: {line}")
        category = video.parent.name
        label = "Normal" if "Normal" in category else category
        crops = range(10) if args.split == "train" else [args.test_crop]
        for crop in crops:
            yield video.with_name(f"{video.stem}__{crop}.npy"), label


def xd_files(args):
    for path in sorted(args.clip_root.rglob("*.npy")):
        match = re.search(r"_label_([A-Z0-9-]+)__(\d+)$", path.stem)
        if not match:
            raise ValueError(f"Expected video_label_CODE__crop.npy: {path}")
        label, crop = match.groups()
        if args.split == "test" and int(crop) != args.test_crop:
            continue
        if not set(label.split("-")) <= {"A", "B1", "B2", "B4", "B5", "B6", "G", "0"} or not label.strip("0-"):
            raise ValueError(f"Invalid XD label: {label}")
        yield path.relative_to(args.clip_root), "A" if label.split("-")[0] == "A" else label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ucf", "xd"])
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("--clip-root", type=Path, required=True)
    parser.add_argument("--i3d-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, help="UCF only, one Class/video.mp4 per line")
    parser.add_argument("--test-crop", type=int, help="Default 5 for UCF, 0 for XD")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.test_crop is None:
        args.test_crop = 5 if args.dataset == "ucf" else 0
    files = ucf_files(args) if args.dataset == "ucf" else xd_files(args)
    rows = []
    for relative, label in files:
        clip = args.clip_root / relative
        i3d = args.i3d_root / relative
        if not i3d.is_file():
            # A single I3D stream may be shared by all CLIP crops.
            i3d = i3d.with_name(re.sub(r"__\d+\.npy$", ".npy", i3d.name))
        for path in (clip, i3d):
            if not path.is_file():
                raise FileNotFoundError(path)
        rows.append((clip.as_posix(), i3d.as_posix(), label))
    if not rows:
        parser.error("No features matched. Check the directories and crop index.")
    output = args.output or Path("list") / f"{args.dataset}_{args.split}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path_clip", "path_I3D", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} pairs to {output}")


if __name__ == "__main__":
    main()
