"""Turn the Fruit-freshness-detection-dataset into a classification dataset.

Source: https://github.com/zijianchen98/Fruit-freshness-detection-dataset
(Apache-2.0). It is an object-detection dataset: each photo has one or more
fruits with a bounding box and a label like "fresh_apple", "normal_banana"
or "rotten_orange".

We crop every box and map the decay level to our 3 classes:
    fresh  -> Fresh
    normal -> Aging
    rotten -> Spoiled

The split into train/val/test is done by PHOTO, not by crop. Otherwise two
fruits from the same photo (same lighting, same table) could land in train
and test, and the test score would look better than it really is.

Usage:
    git clone --depth 1 https://github.com/zijianchen98/Fruit-freshness-detection-dataset raw
    python ml/prepare_data.py --src raw --out data
"""

from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2

LEVEL_TO_CLASS = {"fresh": "Fresh", "normal": "Aging", "rotten": "Spoiled"}
CLASSES = ["Fresh", "Aging", "Spoiled"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="cloned dataset folder")
    ap.add_argument("--out", default="data")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--pad", type=float, default=0.05, help="extra margin around each box")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    xmls = sorted((src / "Annotations").glob("*.xml"))
    rng = random.Random(args.seed)
    rng.shuffle(xmls)
    n = len(xmls)
    split_of = {}
    for i, x in enumerate(xmls):
        split_of[x.stem] = "train" if i < 0.8 * n else ("val" if i < 0.9 * n else "test")

    counts: Counter = Counter()
    for x in xmls:
        tree = ET.parse(x)
        img = cv2.imread(str(src / "JPEGImages" / tree.findtext("filename")))
        if img is None:
            continue
        H, W = img.shape[:2]
        for j, obj in enumerate(tree.findall("object")):
            level = obj.findtext("name").split("_")[0]
            cls = LEVEL_TO_CLASS.get(level)
            if cls is None:
                continue
            b = obj.find("bndbox")
            x0, y0, x1, y1 = (int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
            px, py = int((x1 - x0) * args.pad), int((y1 - y0) * args.pad)
            x0, y0, x1, y1 = max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = cv2.resize(img[y0:y1, x0:x1], (args.size, args.size), interpolation=cv2.INTER_AREA)
            split = split_of[x.stem]
            dest = out / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest / f"{x.stem}_{j}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            counts[(split, cls)] += 1

    summary = {s: {c: counts[(s, c)] for c in CLASSES} for s in ("train", "val", "test")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
