"""scripts/audit_nyu.py — Phase 0 hard-gate data audit.

Verifies the local NYU extraction maps 1:1 onto the official 654-image test split,
checks depth encoding (uint16 = usable; uint8/colormap = visualization → Branch B),
units, and RGB/depth geometry.

Usage:
    python scripts/audit_nyu.py --root nyu_depth_local/nyu-depth-cc93d94b \
        --manifest nyu-depth.ndjson
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger("mde.audit_nyu")


def audit(root: Path, manifest: Path) -> dict:
    report: dict = {}

    # 1. Manifest
    records = []
    with open(manifest) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    dataset_rec = records[0]
    image_recs = [r for r in records if r.get("type") == "image"]
    report["manifest_records"] = len(records)
    report["manifest_images"] = len(image_recs)
    report["dataset_name"] = dataset_rec.get("name")
    report["depth_scale_from_manifest"] = dataset_rec.get("depth_scale")
    report["manifest_url"] = dataset_rec.get("url")

    splits = collections.Counter(r.get("split") for r in image_recs)
    report["manifest_split_counts"] = dict(splits)
    report["val_count_is_654"] = splits.get("val", 0) == 654

    # 2. On-disk layout
    for split in ["train", "val"]:
        img_dir = root / "images" / split
        dep_dir = root / "depth" / split
        if img_dir.is_dir() and dep_dir.is_dir():
            n_img = len(list(img_dir.iterdir()))
            n_dep = len(list(dep_dir.iterdir()))
            report[f"{split}_images"] = n_img
            report[f"{split}_depth"] = n_dep
            report[f"{split}_pairs_match"] = n_img == n_dep

    # 3. Depth encoding + geometry (sample from val)
    dep_files = sorted((root / "depth" / "val").iterdir())
    img_files = sorted((root / "images" / "val").iterdir())
    report["val_depth_files_sampled"] = min(5, len(dep_files))

    depth_dtypes = []
    depth_shapes = []
    depth_maxs = []
    for df in dep_files[:5]:
        a = np.array(Image.open(df))
        depth_dtypes.append(str(a.dtype))
        depth_shapes.append(a.shape)
        depth_maxs.append(float(a.max()))
    report["depth_dtypes"] = depth_dtypes
    report["depth_shapes"] = depth_shapes
    report["depth_max_values"] = depth_maxs
    report["depth_is_uint16"] = all("uint16" in dt for dt in depth_dtypes)

    img_dtypes = []
    img_shapes = []
    for df in img_files[:5]:
        a = np.array(Image.open(df))
        img_dtypes.append(str(a.dtype))
        img_shapes.append(a.shape)
    report["image_dtypes"] = img_dtypes
    report["image_shapes"] = img_shapes

    # 4. Depth units: if max ≈ 10 → meters; ≈ 10000 → mm
    if depth_maxs:
        overall_max = max(depth_maxs)
        report["depth_max_overall_sample"] = overall_max
        report["depth_likely_units"] = "mm" if overall_max > 100 else "meters"
        report["depth_scale_suggested"] = 0.001 if overall_max > 100 else 1.0

    # 5. Stem matching (image/depth pairs)
    img_stems = {p.stem for p in img_files}
    dep_stems = {p.stem for p in dep_files}
    report["val_stems_match"] = img_stems == dep_stems
    report["val_stem_count"] = len(img_stems)

    # Decision
    report["branch"] = "A" if (
        report.get("depth_is_uint16", False)
        and report.get("val_stems_match", False)
        and report.get("val_count_is_654", False)
    ) else "B"
    report["branch_reason"] = (
        "uint16 depth + 654 matching pairs → use local pairs"
        if report["branch"] == "A"
        else "depth not uint16 or count mismatch → fall back to official .mat"
    )

    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Audit NYU Depth V2 local extraction")
    parser.add_argument("--root", required=True, help="local extraction root")
    parser.add_argument("--manifest", required=True, help="nyu-depth.ndjson path")
    parser.add_argument("--out", default="audit_report.json", help="write JSON report")
    args = parser.parse_args()

    report = audit(Path(args.root), Path(args.manifest))
    print(json.dumps(report, indent=2))
    Path(args.out).write_text(json.dumps(report, indent=2))
    logger.info("Audit report → %s (branch=%s)", args.out, report["branch"])


if __name__ == "__main__":
    main()
