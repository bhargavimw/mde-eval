# Data directory (git-ignored). Raw data and extracted datasets are never committed.

## Source

- Local extraction: `nyu_depth_local/nyu-depth-cc93d94b/` (RGB + depth image pairs, produced by
  `scripts/extract_nyu.py` from the Ultralytics NYU Depth mirror).
- Manifest index: `nyu-depth.ndjson` (kept as provenance next to this file).
- Official split reference: `splits.mat` from
  https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html (test = 654 one-based indices into 1449 frames).

## Layout (Branch A — verified image pairs)

```
data/nyu/
├── README.md            # this file: source, checksums, split, units, extraction date
├── val/
│   ├── images/          # 654 RGB images (uint8, 480×640×3)
│   └── depth/           # 654 depth maps (uint16, 480×640, millimeters)
├── train/               # 795 RGB/depth pairs (kept for reference, not used in eval)
├── test_indices.json    # resolved 0-based indices + frame names for the 654 test frames
├── fallback_50.json     # fixed 50-image subset (seed 0)
└── mapping.json         # manifest stem → test index → data/nyu/val path (1:1 verified)
```

## Units and encoding

- **Depth maps:** `uint16` PNG, values in **millimeters**. `depth_scale = 0.001` (÷1000 → meters).
  Recorded in `configs/eval.yaml` under `datasets.nyu.depth_scale`. Never infer units silently.
- **Valid depth range:** `0.001–10 m` (after applying `depth_scale`).
- **Invalid pixels:** Kinect holes stored as 0 mm → mapped to `valid_mask = False` after scaling.
- **Images:** `uint8` RGB JPEG, 480×640×3, scaled to `float32 [0, 1]` by the loader.

## Split

The `val/` directory contains exactly 654 image+depth pairs, matching the official NYU
Depth V2 654-image test split count. The mapping from manifest stems to official test indices
is verified by `scripts/audit_nyu.py` and stored in `mapping.json` + `test_indices.json`.

## Checksums and extraction

- Extraction script: `scripts/extract_nyu.py`
- Extraction date: recorded by `scripts/prepare_nyu.py`
- Source hash: `cc93d94b` (from `data.yaml` in the local extraction)
- Raw extraction is **not** moved or modified; `data/nyu/` references it or holds a verified copy.

## Git-ignore

`data/*`, `checkpoints/*`, `results/*`, and `nyu_depth_local/` are git-ignored.
Only `.gitkeep` placeholders and this README are tracked.
