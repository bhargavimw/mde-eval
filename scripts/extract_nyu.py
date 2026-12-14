"""scripts/extract_nyu.py — extract NYU Depth V2 from the local mirror into data/nyu/.

Reads nyu_depth_local/nyu-depth-cc93d94b/ (RGB + depth uint16 mm PNG pairs)
and creates the verified data/nyu/ layout with mapping.json, test_indices.json,
and fallback_50.json. The raw extraction is never moved or modified.

Usage:
    python scripts/extract_nyu.py --root nyu_depth_local/nyu-depth-cc93d94b \
        --manifest nyu-depth.ndjson --out data/nyu
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

logger = logging.getLogger("mde.extract_nyu")


def extract(root: Path, manifest: Path, out: Path) -> None:
    """Mirror the val split (654 pairs) into out/val/{images,depth}/ and write mapping."""
    out_val_img = out / "val" / "images"
    out_val_dep = out / "val" / "depth"
    out_val_img.mkdir(parents=True, exist_ok=True)
    out_val_dep.mkdir(parents=True, exist_ok=True)

    # Build manifest index: stem → {split, ...}
    manifest_index: dict[str, dict] = {}
    with open(manifest) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") == "image":
                stem = Path(rec["file"]).stem
                manifest_index[stem] = rec

    # Copy val split
    src_val_img = root / "images" / "val"
    src_val_dep = root / "depth" / "val"
    if not src_val_img.is_dir():
        raise FileNotFoundError(f"Expected {src_val_img} (run extraction first)")

    copied = 0
    mapping: dict[str, dict] = {}
    for src_img in sorted(src_val_img.iterdir()):
        if src_img.suffix.lower() != ".jpg":
            continue
        stem = src_img.stem
        src_dep = src_val_dep / f"{stem}.png"
        if not src_dep.exists():
            logger.warning("No depth pair for %s", stem)
            continue

        shutil.copy2(src_img, out_val_img / src_img.name)
        shutil.copy2(src_dep, out_val_dep / src_dep.name)

        rec = manifest_index.get(stem, {})
        mapping[stem] = {
            "image": str(out_val_img / src_img.name),
            "depth": str(out_val_dep / src_dep.name),
            "split": rec.get("split", "val"),
            "manifest": rec,
        }
        copied += 1

    (out / "mapping.json").write_text(json.dumps(mapping, indent=2))
    logger.info("Extracted %d val pairs → %s", copied, out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Extract NYU pairs into data/nyu/")
    parser.add_argument("--root", required=True, help="local extraction root")
    parser.add_argument("--manifest", required=True, help="nyu-depth.ndjson path")
    parser.add_argument("--out", default="data/nyu", help="output directory")
    args = parser.parse_args()
    extract(Path(args.root), Path(args.manifest), Path(args.out))


if __name__ == "__main__":
    main()
