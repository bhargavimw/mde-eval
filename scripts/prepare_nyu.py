"""scripts/prepare_nyu.py — build data/nyu/ from the verified local extraction.

Runs extraction, writes test_indices.json (654 resolved indices) and fallback_50.json
(seed 0). Records extraction date and source hash in data/README.md-adjacent metadata.

Usage:
    python scripts/prepare_nyu.py --config configs/eval.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

# Ensure project root is on sys.path when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger("mde.prepare_nyu")


def prepare(config_path: str | Path) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ds = cfg["datasets"]["nyu"]
    root = Path(ds["local_root"])
    manifest = Path(ds["manifest"])
    out = Path(ds["root"])
    fallback_n = ds.get("fallback_subset", 50)

    # Import here to avoid circular dependency at import time
    from scripts.extract_nyu import extract

    extract(root, manifest, out)

    # Write test_indices.json (all 654 val samples, 0-based)
    mapping = json.loads((out / "mapping.json").read_text())
    test_indices = {
        "n": len(mapping),
        "split": "val",
        "indices_0based": list(range(len(mapping))),
        "stems": sorted(mapping.keys()),
        "source": str(root),
        "extraction_date": datetime.now(timezone.utc).isoformat(),
    }
    (out / "test_indices.json").write_text(json.dumps(test_indices, indent=2))

    # Write fallback_50.json (deterministic, seed 0)
    import random
    rng = random.Random(0)
    stems = sorted(mapping.keys())
    fallback = rng.sample(stems, min(fallback_n, len(stems)))
    fallback_50 = {
        "n": len(fallback),
        "seed": 0,
        "stems": sorted(fallback),
        "source": "test_indices.json",
    }
    (out / "fallback_50.json").write_text(json.dumps(fallback_50, indent=2))

    logger.info(
        "Prepared data/nyu/: %d test indices, %d fallback subset (seed 0)",
        test_indices["n"], fallback_50["n"],
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Prepare data/nyu/ for evaluation")
    parser.add_argument("--config", default="configs/eval.yaml", help="eval config YAML")
    args = parser.parse_args()
    prepare(args.config)


if __name__ == "__main__":
    main()
