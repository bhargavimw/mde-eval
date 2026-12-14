# MDE Benchmark

**Benchmarking Monocular Depth Estimation: Accuracy, Robustness, and Uncertainty.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-pytest-green)
![License](https://img.shields.io/badge/code%20license-MIT-blue)
![Status](https://img.shields.io/badge/status-in%20development-orange)

A small, reproducible, **evaluation-only** benchmark that compares two open-weight monocular depth
estimation models on single RGB images under one common protocol — then asks the probabilistic
question: *can a model tell us when its own depth prediction is wrong?*

No training or fine-tuning is performed; pretrained weights are used as-is.

## Research questions

1. **Accuracy** — how do the models rank on NYU Depth V2 under one stated protocol?
2. **Protocol sensitivity** — does per-image scale+shift vs. median-scaling alignment change the ranking?
3. **Robustness** — how does error grow under noise, blur, low light, and JPEG compression?
4. **Uncertainty** — does a cheap, training-free uncertainty signal track real error, and is it calibrated?
5. **Efficiency** — accuracy vs. latency and memory on an 8 GB consumer GPU.

**Design highlights**

- One protocol for all models: alignment fitted in each model's **native output space**, config-driven
  crops/depth caps, predictions (never GT) resized, per-image metrics with paired bootstrap CIs.
- **Two-stage pipeline** (`predict` → `score`): predictions are cached once; protocol changes,
  re-scoring, and uncertainty analysis never re-run the GPU.
- Every reported number states **dataset, model variant, and alignment protocol**.
- Training-free uncertainty: TTA variance, model disagreement, sparsification/AUSE, calibration.

> **Implementation status.** The repository is under active development per [`PLAN.md`](PLAN.md).
> Commands below document the target CLI; the model wrappers and eval loop are being implemented.
> Agent/contributor contract: [`AGENTS.md`](AGENTS.md).

## Models

| Model | Checkpoint (Hugging Face) | Output | Params | License |
|---|---|---|---|---|
| Depth Anything V2 — Small | [`depth-anything/Depth-Anything-V2-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | relative disparity | ~24.8 M | Apache-2.0 |
| ZoeDepth — NK | [`Intel/zoedepth-nyu-kitti`](https://huggingface.co/Intel/zoedepth-nyu-kitti) | **metric depth (m)** | measured at runtime | MIT (repo)* |

\* License per the [official ZoeDepth repository](https://github.com/isl-org/ZoeDepth); the model-card
tag is being confirmed. DA2 Base/Large are CC-BY-NC-4.0 and are **not** used; Small is Apache-2.0
([official statement](https://github.com/DepthAnything/Depth-Anything-V2)).

**Important caveat:** ZoeDepth-NK was fine-tuned on NYU Depth V2 *train*. It serves as an **in-domain
metric reference, not a zero-shot model**. MiDaS/DPT-Large is available as a disabled registry entry
for an optional third baseline.

## Dataset

**NYU Depth V2 — official 654-image test split** (indoor, dense Kinect GT).

- Source of truth for the split: `splits.mat` from the
  [official dataset page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html); ground truth from the
  labeled dataset (`nyu_depth_v2_labeled.mat`, 1449 frames, meters) or a **verified** local mirror.
- This repo was seeded from a local extraction (`nyu_depth_local/`, RGB+depth image pairs with an
  `.ndjson` index). **A mirror is only used after `scripts/audit_nyu.py` proves a 1:1 mapping to the
  official test indices and real metric depth encoding** (uint16/float — not 8-bit visualizations).
  Otherwise the official `.mat` is used. See `data/README.md` for provenance, units, and checksums.
- Depth range `0.001–10 m`; default Eigen crop `[45:471, 41:601]` on 480×640 (configurable, stated in
  every table). A fixed 50-image subset (seed 0) supports fast iteration.
- `data/`, `checkpoints/`, and `results/` are **git-ignored** — no datasets or weights are committed.

## Evaluation protocol (summary)

| Aspect | Setting |
|---|---|
| Alignment — primary | per-image least-squares **scale+shift in native output space** (disparity for DA2); depth = reciprocal, clamped |
| Alignment — secondary | **median scaling** (scale only, native space) |
| Metric models | evaluated directly in meters, **no alignment** (predictions clamped to the depth range) |
| Masking | valid GT only: finite and within `(0.001, 10)` m |
| Resizing | predictions → GT resolution (bilinear); **GT never resized** |
| Metrics | AbsRel, SqRel, RMSE, RMSE(log), SILog (λ = 1.0), δ1/δ2/δ3 — per image, averaged over images |
| Statistics | per-image CSVs; paired bootstrap 95% CIs (10k resamples, seed 0) |
| Efficiency | params, median/p90 latency (10 warm-ups, ≥50 timed, CUDA-synchronized), peak VRAM, resolution |
| Robustness | Gaussian noise / motion blur / brightness / JPEG × 3 severities, fixed 100-image subset |
| Uncertainty | TTA variance (5 variants, 150-image subset), 2-model disagreement, Spearman ρ, sparsification/AUSE, calibration |

Full definitions and rules: [`AGENTS.md` §5](AGENTS.md).

## Getting started

### 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **RTX 50-series (Blackwell, sm_120) GPUs require PyTorch ≥ 2.7 with CUDA 12.8 wheels:**
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
> ```
> Verify before anything else:
> ```bash
> python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
> ```

Core dependencies: `torch`, `torchvision`, `transformers>=4.45` (Depth Anything V2 support), `numpy`,
`scipy`, `h5py`, `pillow`, `opencv-python-headless`, `pandas`, `matplotlib`, `pyyaml`, `tqdm`, `pytest`.

### 2. Tests

```bash
pytest -q            # fast unit tests: metrics, alignment, dataset contract (no GPU needed)
pytest -q -m slow    # wrapper smoke tests (GPU + weight downloads)
```

### 3. Data preparation

```bash
# Audit the local extraction: manifest, official-split mapping, depth encoding, units, geometry
python scripts/audit_nyu.py --root nyu_depth_local/nyu-depth-cc93d94b --manifest nyu-depth.ndjson

# Build data/nyu: verified mapping (or official .mat fallback), test_indices.json, fallback_50.json
python scripts/prepare_nyu.py --config configs/eval.yaml
```

## Usage

```bash
# Quick smoke run on the fixed 50-image subset
python -m src.evaluate --model depth_anything_v2_small --dataset nyu \
    --config configs/eval.yaml --stage predict --max-images 50

# Full evaluation, stage 1: inference + cached predictions + timing (run per model, sequentially)
python -m src.evaluate --model depth_anything_v2_small --dataset nyu --config configs/eval.yaml --stage predict
python -m src.evaluate --model zoedepth_nk            --dataset nyu --config configs/eval.yaml --stage predict

# Stage 2: alignment + metrics from cache (no GPU needed)
python -m src.evaluate --model depth_anything_v2_small --dataset nyu --config configs/eval.yaml --stage score

# Or everything in one sweep (sequential models, memory cleanup between)
python scripts/run_sweep.py --config configs/sweep.yaml
```

### Reproducing every table and figure

| Artifact | Command | Output |
|---|---|---|
| Core tables (both protocols) + bootstrap CIs | `python scripts/make_tables.py --results results/ --out results/summary/` | `results/summary/*.md/.csv` |
| Re-score under the secondary protocol | `python scripts/rescore.py --results results/ --alignment median_scale` | new timestamped run |
| Efficiency table | included in `make_tables.py` (from `timing.json`) | `results/summary/efficiency.*` |
| Robustness (Extended) | `python scripts/run_sweep.py --config configs/sweep.yaml --corruptions configs/corruptions.yaml` | `results/nyu/<model>/corruptions/…` |
| Uncertainty (Stretch) | `python scripts/run_uncertainty.py --config configs/uncertainty.yaml` | `results/uncertainty/…` |
| Qualitative grid + plots | `python scripts/make_figures.py --results results/ --out report/figures/` | `report/figures/*` |
| Report | `report/report.md` → PDF | `report/` |

### Run artifacts

Every run writes to `results/nyu/<model>/<timestamp>/`:

```
config_resolved.yaml   env.json (git hash, library versions, GPU, seed)
per_image.csv          summary.json (means + protocol label)
preds/*.npz            timing.json
```

Earlier runs are never overwritten. Small summary tables are committable; raw outputs are not.

## Repository layout

```
├── AGENTS.md / README.md / PLAN.md    # agent contract · front page · operational plan
├── requirements.txt  configs/         # pinned deps · YAML (eval, models, sweep, corruptions, uncertainty)
├── src/                               # datasets/ models/ metrics.py align.py evaluate.py viz.py …
├── scripts/                           # audit/prepare data, sweeps, re-scoring, tables, figures
├── tests/                             # metrics, alignment, dataset contract, wrapper smoke tests
├── data/ checkpoints/ results/        # git-ignored
├── report/                            # 4–6 page report + figures
└── notebooks/                         # exploration only
```

## Hardware notes

Developed on an **NVIDIA RTX 5050 (8 GB VRAM)**, 24 GB RAM. Models run sequentially in fp16
(verified against fp32 on a small subset), batch size 1–4; GPU memory is freed between models.
Expected peaks: DA2-Small < 1 GB, ZoeDepth ~3 GB. Fallback for heavier experiments: Kaggle free GPU.

## Limitations

- **Two checkpoints, one dataset** — findings characterize these models under this protocol, not MDE in general.
- ZoeDepth-NK is **in-domain** on NYU (fine-tuned on its train split); it is not a zero-shot reference.
- Kinect GT carries sensor noise and missing regions; "zero-shot" claims are limited by training-data overlap.
- TTA variance captures only part of predictive uncertainty; two-model disagreement is a coarse proxy.
- Results depend on the exact checkpoints, input resolutions, preprocessing, crop, depth cap, and SILog λ —
  all recorded in each run's resolved config.

## Citation

If you use this benchmark, please cite the underlying dataset and models:

```bibtex
@inproceedings{silberman2012indoor,
  title     = {Indoor Segmentation and Support Inference from RGBD Images},
  author    = {Silberman, Nathan and Hoiem, Derek and Kohli, Pushmeet and Fergus, Rob},
  booktitle = {ECCV},
  year      = {2012}
}

@inproceedings{yang2024depthanythingv2,
  title     = {Depth Anything V2},
  author    = {Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  booktitle = {NeurIPS},
  year      = {2024}
}

@article{bhat2023zoedepth,
  title   = {ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth},
  author  = {Bhat, Shariq Farooq and Birkl, Reiner and Wofk, Diana and Wonka, Peter and M{\"u}ller, Matthias},
  journal = {arXiv preprint arXiv:2302.12288},
  year    = {2023}
}

@article{ranftl2022midas,
  title   = {Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer},
  author  = {Ranftl, Ren{\'e} and Lasinger, Katrin and Hafner, David and Schindler, Konrad and Koltun, Vladlen},
  journal = {IEEE TPAMI},
  year    = {2022}
}
```

## License

Benchmark **code**: MIT (add a `LICENSE` file at the repo root).
**Model weights and data are not covered by this license** — they retain their own terms:
DA2-Small Apache-2.0; ZoeDepth MIT (repo); NYU Depth V2 — see the
[official page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) for usage terms (research use).

## Acknowledgments

Built on the open-source ecosystem: [Hugging Face Transformers](https://github.com/huggingface/transformers),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2),
[ZoeDepth](https://github.com/isl-org/ZoeDepth), [MiDaS](https://github.com/isl-org/MiDaS),
and the NYU Depth V2 dataset by Silberman et al.