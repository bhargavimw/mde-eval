# MDE Benchmark

**Benchmarking Monocular Depth Estimation Models: Accuracy, Robustness, and Uncertainty.**

A small, reproducible, evaluation-only benchmark that compares open-weight
monocular depth estimation models (MiDaS/DPT, Depth Anything V2, ZoeDepth) on
single RGB images under one common protocol, then asks the probabilistic
question: *can a model tell us when its own depth prediction is wrong?*

No training or fine-tuning is performed; pretrained weights are used as-is.

## Core protocol

- Dataset: NYU Depth V2 standard 654-image test split (indoor, dense GT).
- Metrics: AbsRel, SqRel, RMSE, RMSE(log), SILog, delta1/2/3 — computed per
  image, averaged over images.
- Alignment: per-image scale+shift (primary) and median scaling (secondary),
  reported separately per table.
- Efficiency: parameters, latency (ms/image), peak GPU memory on an RTX 5050
  (8 GB VRAM).

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run the test suite
pytest -q

# 4. Run an evaluation (placeholder until model wrappers are implemented)
python -m src.evaluate --model depth_anything_v2_small --dataset nyu --config configs/eval.yaml
```

## Repository layout

See `AGENTS.md` section 7 for the full structure, section 5 for the
evaluation protocol, and section 2 for the Core/Extended/Stretch priority
tiers. Data (`data/`), checkpoints (`checkpoints/`), and results
(`results/`) are git-ignored and must be downloaded separately — no datasets
or model weights are committed.
