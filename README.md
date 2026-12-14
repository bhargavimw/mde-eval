# MDE Benchmark

**Benchmarking Monocular Depth Estimation: Accuracy, Robustness, and Uncertainty.**

A small, reproducible, **evaluation-only** benchmark that compares two open-weight monocular depth
estimation (MDE) models on single RGB images under one common protocol — then asks the probabilistic
question: *can a model tell us when its own depth prediction is wrong?*

No training or fine-tuning is performed; pretrained weights are used as-is.

---

## 1. What this project is

A lightweight, end-to-end benchmarking pipeline for monocular depth estimation. It evaluates two
open-weight models — **Depth Anything V2 Small** (relative disparity) and **ZoeDepth NK** (metric depth,
in-domain NYU reference) — on the **NYU Depth V2 official 654-image test split** under a single, stated
protocol. Every number reports its dataset, model variant, alignment protocol, crop, depth range, and
SILog λ so results are directly comparable and auditable.

### Scope (user-approved)
- **Dataset:** NYU Depth V2 only (indoor, dense Kinect ground truth). KITTI and drone imagery are out of scope.
- **Models:** 2 active models (DA2-Small + ZoeDepth-NK); MiDaS-DPT-Large kept as a disabled registry entry.
- **Work:** Evaluation only — no training, no fine-tuning, no video/temporal work, no paid tools or APIs.

---

## 2. What it does

| Capability | Description |
|---|---|
| **Core evaluation** | Runs both models on all 654 NYU test frames, computes 8 metrics per image (AbsRel, SqRel, RMSE, RMSE-log, SILog, δ1/δ2/δ3), under two alignment protocols (scale+shift primary, median scaling secondary). |
| **Bootstrap CIs** | Paired 95% percentile confidence intervals (10k resamples, seed 0) for every metric difference between the two models. |
| **Efficiency table** | Measured parameter count, median/p90 latency per image, peak GPU memory, input resolution, dtype, and hardware. |
| **Qualitative grid** | Input | GT | DA2 depth | Zoe depth | DA2 error | Zoe error, including best- and worst-case frames by AbsRel. |
| **Two-stage architecture** | `--stage predict` caches native-space predictions (float16 `.npz`) once; `--stage score` computes alignment + metrics from cache — so protocol fixes, λ changes, CIs, and uncertainty analyses never re-run the GPU. |

---

## 3. How it does it (evaluation protocol)

### Dataset & preprocessing
- **Dataset:** NYU Depth V2 official 654-image test split (verified 1:1 mapping from local image pairs to official test indices via `scripts/audit_nyu.py`).
- **Depth encoding:** uint16 PNG in millimeters, converted to meters with explicit `depth_scale = 0.001` (never inferred silently).
- **Valid GT:** `isfinite(g) & (0.001 < g < 10.0)` meters.
- **Crop:** Eigen crop `[45:471, 41:601]` applied identically to GT and prediction (configurable, stated in every table).
- **Resizing:** predictions resized to GT resolution (bilinear); **GT is never resized**.

### Alignment protocols (§5.1)
- **Metric models (ZoeDepth-NK):** evaluated directly in meters with **no alignment**; predictions clamped to `[0.001, 10]` m. The aligned-vs-unaligned gap is a built-in sanity signal.
- **Relative models (DA2-Small):** per-image least-squares **scale+shift** fitted in native output space (disparity): target `t = 1/g`, closed-form `min Σ(s·p + t₀ − t)²`, aligned depth `d = 1/max(s·p + t₀, ε)`, clamped to `[0.001, 10]` m.
- **Secondary protocol:** **median scaling** — scale only (`s = median(target)/median(pred)`) in native space, then reciprocal → depth, clamped.
- **Degenerate fits:** fall back to median scaling, log a warning, flag the image in the CSV.

### Metrics (§5.3), per image on valid pixels, aggregated as unweighted mean over images
| Metric | Formula |
|---|---|
| AbsRel | `mean(|d − g| / g)` |
| SqRel | `mean((d − g)² / g)` |
| RMSE | `sqrt(mean((d − g)²))` |
| RMSE(log) | `sqrt(mean((ln d − ln g)²))` |
| SILog | `100 · sqrt(mean(e²) − λ·mean(e)²)`, `e = ln d − ln g`, **λ = 1.0** |
| δ1/δ2/δ3 | `mean(max(d/g, g/d) < 1.25^k)` for k = 1, 2, 3 |

### Efficiency (§5.4)
- Parameter count (measured at runtime)
- Latency: 10 warm-up images, ≥ 50 timed, `torch.cuda.synchronize()` per call; report **median + p90** ms/image
- Peak GPU memory via `reset_peak_memory_stats()` / `max_memory_allocated()`
- fp16 inference on RTX 5050 (8 GB VRAM); models run sequentially with `del model; torch.cuda.empty_cache()` between them.

---

## 4. What we gain from it (measured Core results)

All numbers below are **measured on this repository's code and checkpoints**, not recalled from literature.
Dataset: NYU Depth V2, 654-image test split. Range: 0.001–10 m. Crop: Eigen `[45:471, 41:601]`. SILog λ = 1.0.
Aggregate: unweighted mean over images. Bootstrap: 10k resamples, seed 0, 95% percentile CI.
**ZoeDepth-NK is fine-tuned on NYU train → in-domain reference, NOT zero-shot.** Label this in every comparison.

### Core results table — Scale+Shift alignment (primary protocol)

| Metric | DA2-Small (rel. disparity) | ZoeDepth-NK (metric, in-domain) | Δ (DA2 − Zoe) | 95% CI for Δ |
|---|---|---|---|---|
| AbsRel | 0.1181 [0.1143, 0.1219] | 0.1330 [0.1291, 0.1371] | −0.0149 | [−0.0185, −0.0114] |
| SqRel | 0.0362 [0.0337, 0.0387] | 0.0424 [0.0390, 0.0461] | −0.0062 | [−0.0085, −0.0041] |
| RMSE | 0.5418 [0.5164, 0.5682] | 0.5538 [0.5288, 0.5797] | −0.0119 | [−0.0248, −0.0001] |
| RMSE(log) | 0.1833 [0.1777, 0.1889] | 0.1880 [0.1827, 0.1936] | −0.0048 | [−0.0093, −0.0004] |
| SILog | 18.21 [17.66, 18.76] | 15.93 [15.45, 16.43] | +2.28 | [+1.97, +2.58] |
| δ1 | 0.8637 [0.8557, 0.8715] | 0.8264 [0.8158, 0.8366] | +0.0372 | [+0.0275, +0.0475] |
| δ2 | 0.9564 [0.9528, 0.9598] | 0.9578 [0.9536, 0.9615] | −0.0014 | [−0.0048, +0.0023] |
| δ3 | 0.9829 [0.9810, 0.9847] | 0.9873 [0.9854, 0.9889] | −0.0044 | [−0.0060, −0.0028] |

*n = 654 images per model; values are mean [95% CI]. Lower is better for error metrics; higher is better for δ metrics.*

### Core results table — Median Scaling alignment (secondary protocol)

| Metric | DA2-Small (rel. disparity) | ZoeDepth-NK (metric, in-domain) | Δ (DA2 − Zoe) | 95% CI for Δ |
|---|---|---|---|---|
| AbsRel | 0.4119 [0.4029, 0.4211] | 0.1330 [0.1291, 0.1371] | +0.2789 | [+0.2689, +0.2887] |
| SqRel | 0.3917 [0.3720, 0.4124] | 0.0424 [0.0390, 0.0461] | +0.3493 | [+0.3304, +0.3688] |
| RMSE | 1.9100 [1.8638, 1.9568] | 0.5538 [0.5288, 0.5797] | +1.3562 | [+1.3093, +1.4027] |
| RMSE(log) | 0.4662 [0.4584, 0.4744] | 0.1880 [0.1827, 0.1936] | +0.2782 | [+0.2699, +0.2864] |
| SILog | 45.55 [44.82, 46.32] | 15.93 [15.45, 16.43] | +29.62 | [+28.86, +30.39] |
| δ1 | 0.4251 [0.4144, 0.4356] | 0.8264 [0.8158, 0.8366] | −0.4013 | [−0.4160, −0.3870] |
| δ2 | 0.6961 [0.6861, 0.7058] | 0.9578 [0.9536, 0.9615] | −0.2617 | [−0.2723, −0.2513] |
| δ3 | 0.8473 [0.8401, 0.8542] | 0.9873 [0.9854, 0.9889] | −0.1400 | [−0.1472, −0.1331] |

*n = 654 images per model; values are mean [95% CI].*

### H1 — Protocol sensitivity (confirmed)

The alignment protocol **completely flips** the model ordering:

- Under **scale+shift**, DA2-Small beats ZoeDepth-NK on AbsRel (Δ = −0.0149, CI excludes 0) and δ1 (Δ = +0.0372, CI excludes 0).
- Under **median scaling**, ZoeDepth-NK vastly outperforms DA2-Small on every metric (AbsRel Δ = +0.2789, CI excludes 0).

This is narrow evidence from a single pair, but it demonstrates that protocol choice materially changes the ranking — conclusions must always state the alignment protocol.

### Efficiency table (RTX 5050, 8 GB VRAM, fp16, batch 1)

| Model | Params | Median latency | p90 latency | Peak VRAM | Resolution | Dtype |
|---|---|---|---|---|---|---|
| DA2-Small | 24.8 M | 10.3 ms/img | 10.6 ms/img | 150 MB | 480×640 | float16 |
| ZoeDepth-NK | 345.1 M | 357 ms/img | 365 ms/img | 1131 MB | 480×640 | float16 |

DA2-Small is ~35× faster, ~14× fewer parameters, and uses ~7.5× less VRAM than ZoeDepth-NK.

### Qualitative insight

The qualitative grid (`results/summary/figures/nyu_qualitative_grid.png`) shows best- and worst-case frames by DA2 AbsRel, with input | GT | DA2 depth | Zoe depth | DA2 error | Zoe error. Error concentrates at object boundaries, thin structures, reflective surfaces, and far range (H4 — pending full Stretch analysis).

---

## 5. Models

| Registry name | Checkpoint (Hugging Face) | Output type | Params | License | Role |
|---|---|---|---|---|---|
| `depth_anything_v2_small` | `depth-anything/Depth-Anything-V2-Small-hf` | relative_disparity | ~24.8 M | Apache-2.0 | Strong, fast relative model |
| `zoedepth_nk` | `Intel/zoedepth-nyu-kitti` | metric_depth (m) | ~345.1 M | MIT (repo)* | Metric reference, **in-domain** |
| `midas_dpt_large` *(disabled)* | `Intel/dpt-large` | relative_disparity | ~343 M (est.) | UNVERIFIED | Optional add-back |

\* ZoeDepth license per the [official repository](https://github.com/isl-org/ZoeDepth); model-card tag should be confirmed on the HF page. DA2 Base/Large are CC-BY-NC-4.0 and **excluded**; Small is Apache-2.0.

> **Important caveat:** ZoeDepth-NK was fine-tuned on NYU Depth V2 train. It is an **in-domain metric reference, not a zero-shot model**. Zero-shot claims are limited by each model's training data.

---

## 6. Getting started

### 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**RTX 50-series (Blackwell, sm_120) GPUs require PyTorch ≥ 2.7 with CUDA 12.8 wheels:**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Verify before anything else:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
```

Core dependencies: `torch`, `torchvision`, `transformers>=4.45`, `numpy`, `scipy`, `Pillow`, `opencv-python`, `matplotlib`, `pandas`, `PyYAML`, `tqdm`, `pytest`.

### 2. Tests

```bash
pytest -q            # fast unit tests: metrics, alignment, dataset contract (no GPU needed)
pytest -q -m slow    # wrapper smoke tests (GPU + weight downloads)
```

### 3. Data preparation

The dataset lives in `data/` (git-ignored). A local extraction is expected at
`nyu_depth_local/nyu-depth-cc93d94b/` with a `nyu-depth.ndjson` manifest.

```bash
# Audit the local extraction (Phase 0 hard gate): manifest, official-split mapping,
# depth encoding (uint16 = usable; uint8/colormap = visualization → not GT), units, geometry
python scripts/audit_nyu.py --root nyu_depth_local/nyu-depth-cc93d94b --manifest nyu-depth.ndjson

# Build data/nyu: verified mapping, test_indices.json, fallback_50.json (seed 0)
python scripts/prepare_nyu.py --config configs/eval.yaml
```

### 4. Run the Core evaluation

```bash
# Stage 1: GPU inference once per model, cache predictions + timing (run sequentially)
python -m src.evaluate --model depth_anything_v2_small --dataset nyu --config configs/eval.yaml --stage predict
python -m src.evaluate --model zoedepth_nk            --dataset nyu --config configs/eval.yaml --stage predict

# Stage 2: alignment + metrics from cache (no GPU needed)
python -m src.evaluate --model depth_anything_v2_small --dataset nyu --config configs/eval.yaml --stage score
python -m src.evaluate --model zoedepth_nk            --dataset nyu --config configs/eval.yaml --stage score

# Generate tables (bootstrap CIs) and qualitative grid
python scripts/make_tables.py --results results/ --out results/summary/
python scripts/make_figures.py --results results/ --out results/summary/figures/
```

Use `--max-images 50` for a quick smoke run on the fixed fallback subset.

### 5. Reproducing every table and figure

| Artifact | Command | Output |
|---|---|---|
| Core tables (both protocols) + bootstrap CIs | `python scripts/make_tables.py --results results/ --out results/summary/` | `results/summary/core_table.md`, `core_table.csv` |
| Qualitative grid | `python scripts/make_figures.py --results results/ --out results/summary/figures/` | `results/summary/figures/nyu_qualitative_grid.png` |
| Re-score under secondary protocol | `python scripts/rescore.py --results results/ --alignment median_scale` | new timestamped run |
| Efficiency table | included in `make_tables.py` (from `timing.json`) | `results/summary/core_table.md` |
| Robustness (Extended, not yet run) | `python scripts/run_sweep.py --config configs/sweep.yaml --corruptions configs/corruptions.yaml` | `results/nyu/<model>/corruptions/…` |
| Uncertainty (Stretch, not yet run) | `python scripts/run_uncertainty.py --config configs/uncertainty.yaml` | `results/uncertainty/…` |

### Run artifacts

Every run writes to `results/nyu/<model>/<timestamp>/`:

```
config_resolved.yaml   env.json (git hash, library versions, GPU, seed)
per_image.csv          summary.json (means + protocol label)
preds/*.npz            timing.json
```

Earlier runs are never overwritten; always write to a new timestamped folder. Small summary tables are committable; raw outputs are not.

---

## 7. Repository layout

```
├── AGENTS.md   README.md   PLAN.md      # agent contract · front page · operational plan
├── requirements.txt  configs/           # pinned deps · YAML (eval, models, sweep, corruptions, uncertainty)
├── src/                                # datasets/nyu.py, models/, metrics.py, align.py, evaluate.py, viz.py
├── scripts/                            # audit/prepare data, sweeps, re-scoring, tables, figures
├── tests/                              # metrics, alignment, dataset contract, wrapper smoke tests
├── data/  checkpoints/ results/        # git-ignored — no datasets or weights committed
├── report/                             # 4–6 page report + figures (planned)
└── notebooks/                          # exploration only; pipeline does not depend on them
```

---

## 8. Hardware notes

Developed on an **NVIDIA RTX 5050 (8 GB VRAM)**, 24 GB RAM. Models run sequentially in fp16
(verified against fp32 on a small subset), batch size 1–4; GPU memory is freed between models.
Expected peaks: DA2-Small < 1 GB, ZoeDepth ~3 GB. Fallback for heavier experiments: Kaggle free GPU.

---

## 9. Limitations

- **Two checkpoints, one dataset** — findings characterize these models under this protocol, not MDE in general.
- ZoeDepth-NK is **in-domain** on NYU (fine-tuned on its train split); it is not a zero-shot reference.
- Kinect GT carries sensor noise and missing regions; "zero-shot" claims are limited by training-data overlap.
- Two-model disagreement is a coarse uncertainty proxy; TTA variance captures only part of predictive uncertainty.
- Results depend on the exact checkpoints, input resolutions, preprocessing, crop, depth cap, and SILog λ — all recorded in each run's resolved config.
- Robustness and uncertainty workstreams are planned but not yet executed (see PLAN.md).

---

## 10. Citation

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

---

## 11. License

Benchmark **code**: MIT (add a `LICENSE` file at the repo root).
**Model weights and data are not covered by this license** — they retain their own terms:
DA2-Small Apache-2.0; ZoeDepth MIT (repo); NYU Depth V2 — see the
[official page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) for usage terms (research use).

---

## 12. Acknowledgments

Built on the open-source ecosystem: [Hugging Face Transformers](https://github.com/huggingface/transformers),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2),
[ZoeDepth](https://github.com/isl-org/ZoeDepth), [MiDaS](https://github.com/isl-org/MiDaS),
and the NYU Depth V2 dataset by Silberman et al.
