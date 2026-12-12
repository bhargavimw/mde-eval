# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Gemini CLI, etc.) working in this repository.
Read this file fully before making any change. It is derived from the project description
"Benchmarking Monocular Depth Estimation Models: Accuracy, Robustness, and Uncertainty".

## 1. Project in one paragraph

We build a small, reproducible benchmark that compares open-weight monocular depth estimation
(MDE) models on single RGB images under one common protocol, then test a probabilistic question:
**can a model tell us when its own depth prediction is wrong?** The project is **evaluation only**:
use pretrained weights, never train or fine-tune unless the user explicitly asks.
**Hard time limit: about 2 days.** Prefer a finished core over an ambitious unfinished extension.

### Research questions (every piece of code should serve one of these)
1. **Accuracy:** how do models rank on standard datasets under one stated protocol?
2. **Protocol sensitivity:** how much does alignment (per-image scale+shift vs. median scaling) change the ranking?
3. **Generalization:** which models hold up across domains (indoor to outdoor/unseen)?
4. **Robustness:** how does error grow under blur, noise, low light, JPEG compression?
5. **Uncertainty:** does a cheap uncertainty signal correlate with real error, and is it calibrated?
6. **Efficiency:** accuracy vs. latency/memory on an 8 GB consumer GPU.

### Non-goals
Training/fine-tuning, video or temporal consistency, new architectures, paid tools or APIs.
**Use free and open-source tools and open-weight models only.**

## 2. Priority tiers (follow strictly)

| Tier | Content | Rule |
|---|---|---|
| **Core** | 3 models x 1 dataset (NYU Depth V2), metrics, both alignment protocols, efficiency table, qualitative grid | Must finish first |
| **Extended** | Second dataset (KITTI Eigen split), corruption robustness | Only after Core is done and sanity-checked |
| **Stretch** | Uncertainty analysis (TTA variance, sparsification/AUSE, calibration), Marigold, drone-image study | Only if time remains |

If time runs short, cut from the bottom of the table, **never from the top**. Do not start an
Extended or Stretch task while a Core task is incomplete. Tell the user when a tier is done.

### Suggested schedule
- **Day 1 (Core):** env + data (1.5 h) -> metrics/alignment with tests (2 h) -> 3 model wrappers + smoke test (2.5 h) -> full eval run (2 h) -> first table + sanity check (1 h).
- **Day 2:** efficiency, second alignment, bootstrap CIs (2 h) -> uncertainty or robustness (2.5 h) -> qualitative figures (1.5 h) -> report + README (2.5 h).
- **Checkpoint:** end of Day 1 must produce a complete Core table. If not, drop Extended on Day 2.

## 3. Models

| Model | Output type | Role |
|---|---|---|
| MiDaS / DPT | Relative (inverse depth) | Classic baseline |
| Depth Anything V2 (small/base) | Relative (metric variants exist) | Strong, fast |
| ZoeDepth | Metric | Metric reference |
| Marigold (optional, Stretch) | Relative, diffusion-based | Multi-sample uncertainty; slow |

Rules:
- Record per model: name, variant/size, checkpoint source (repo id or URL), license, and whether output is **metric**, **relative depth**, or **relative disparity/inverse depth**.
- **Verify the exact checkpoint and license from the official page before adding a model.** Never guess weight URLs. If unverified, mark it `UNVERIFIED` in the config and tell the user.
- Prefer Hugging Face `transformers`/`diffusers` or the official repo, whichever is simpler and more stable.
- Note which datasets each model was trained on; this limits any "zero-shot" claim.

## 4. Datasets

| Dataset | Domain | GT | Use |
|---|---|---|---|
| NYU Depth V2 (standard 654-image test split) | Indoor | Dense | Primary (Core) |
| KITTI (Eigen test split) | Outdoor driving | Sparse LiDAR | Extended |
| Own drone images | Aerial | Usually none | Qualitative only |

- Data lives in `data/`, **git-ignored**. Never commit raw data or weights.
- One loader per dataset in `src/datasets/`, returning `(image, gt_depth, valid_mask, meta)`.
- Record the download source and exact split file in `data/README.md`.
- Keep a small fallback subset (e.g. 50 images) so the pipeline can be tested quickly.
- Drone images without ground truth get **qualitative analysis only**. Never report numeric accuracy for them.

## 5. Evaluation protocol (do not change silently)

### 5.1 Alignment
- **Metric models:** evaluate directly in meters, no alignment.
- **Relative models:** per-image least-squares **scale and shift** fitted in the model's native output space (inverse depth/disparity for MiDaS-style models), then convert to depth and clamp to a valid positive range.
- **Secondary protocol:** median scaling (scale only).
- Every reported number must state its alignment protocol. Never mix aligned and unaligned results in one table without labels.

### 5.2 Masking, ranges, resizing
- Evaluate only on pixels with valid GT.
- Depth caps and crops come from config (e.g. NYU 0.001-10 m; KITTI 1e-3-80 m with Garg/Eigen crop), not hard-coded.
- Resize **predictions** to GT resolution (bilinear) before metrics. Never resize GT.

### 5.3 Metrics (`src/metrics.py`, unit-tested)
AbsRel, SqRel, RMSE, RMSE(log), SILog, and delta1/delta2/delta3
(fraction of pixels with max(d/d*, d*/d) < 1.25, 1.25^2, 1.25^3).
Compute per image, average over images (state this), and **save per-image values** so we can do
paired comparisons and bootstrap confidence intervals.

### 5.4 Efficiency
Per model: parameter count, latency in ms/image (after warm-up, with `torch.cuda.synchronize()`),
peak GPU memory, input resolution, and the hardware used.

### 5.5 Robustness (Extended)
Apply corruptions at **3 severities** to a fixed subset with a fixed seed: Gaussian noise,
motion/defocus blur, brightness reduction, JPEG compression. Report how AbsRel and delta1 degrade
per model.

### 5.6 Uncertainty (Stretch, the probabilistic core)
Generate uncertainty maps without retraining:
- **TTA variance:** predict on flipped/rescaled/color-jittered versions, align them, take per-pixel variance.
- **Model disagreement:** variance across different models' aligned predictions.
- **Multi-sample variance:** from Marigold sampling, if included.

Evaluate whether uncertainty tracks error:
- Spearman correlation between uncertainty and absolute error.
- **Sparsification curves and AUSE** (remove most uncertain pixels first; compare to random and oracle ordering).
- **Calibration:** bin pixels by predicted uncertainty, compare to observed error (reliability-style plot).

## 6. Hypotheses (test them, do not assume them)
- H1: model ranking changes between scale+shift alignment and median scaling for at least one pair.
- H2: models trained on larger, more diverse data degrade less under domain shift and corruption.
- H3: TTA variance correlates positively with error but is poorly calibrated in absolute terms.
- H4: errors concentrate at object boundaries, thin structures, reflective surfaces, and far range.

Report what is measured, even if it contradicts these.

## 7. Repository structure

```
.
├── AGENTS.md
├── README.md                 # exact reproduction steps for every table
├── requirements.txt          # pinned versions
├── configs/                  # YAML: datasets, models, eval, corruptions
├── data/                     # git-ignored; see data/README.md
├── checkpoints/              # git-ignored
├── src/
│   ├── datasets/             # one loader per dataset
│   ├── models/               # one wrapper per model
│   ├── metrics.py
│   ├── align.py              # scale+shift and median scaling
│   ├── corruptions.py        # Extended
│   ├── uncertainty.py        # Stretch: TTA variance, AUSE, calibration
│   ├── evaluate.py           # main eval loop
│   └── viz.py                # depth colormaps, error maps, plots
├── scripts/                  # data prep, sweeps, table/figure generation
├── tests/
├── results/                  # git-ignored raw outputs; small summaries may be committed
└── notebooks/                # exploration only; pipeline must not depend on them
```

### Common model interface
```python
class DepthModel:
    name: str
    output_type: Literal["metric_depth", "relative_depth", "relative_disparity"]

    def load(self, device: str, dtype: str) -> None: ...
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B,3,H,W) float in [0,1]. Returns (B,1,H,W) in the model's native output space."""
```
Model-specific preprocessing (normalization, resizing to multiples of 14/32, etc.) lives **inside** the wrapper.

## 8. Environment and compute

- Python 3.10+ in an isolated environment, pinned dependencies.
- Hardware: NVIDIA RTX 5050 (8 GB VRAM), 24 GB RAM. Fallback: Kaggle free GPU for heavy models.
- Use fp16/bf16 inference (verify on a small subset that results do not shift materially), batch size 1-4 (configurable), run models **sequentially**, and free GPU memory between them (`del model; torch.cuda.empty_cache()`).
- Slow models (diffusion) need `--max-images` and a cheap config.
- RTX 50-series GPUs need a recent PyTorch build with matching CUDA. **Verify GPU + PyTorch first thing on Day 1.**

## 9. Commands (adjust as the project takes shape)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python -m src.evaluate --model depth_anything_v2_small --dataset nyu --config configs/eval.yaml
python scripts/run_sweep.py --config configs/sweep.yaml
python scripts/make_tables.py --results results/
```

## 10. Coding and testing conventions

- Type hints on public functions; short docstrings stating tensor shapes and units.
- All settings via config files or CLI flags; no magic numbers.
- Set and log seeds (`random`, `numpy`, `torch`).
- Use `logging`, not bare `print`, in library code.
- Each run writes to `results/<dataset>/<model>/<timestamp>/` with: resolved config, git commit hash, library versions, per-image metrics (CSV), and aggregate summary (JSON).

Tests required before calling any change done:
- `tests/test_metrics.py`: hand-computed values on tiny arrays, edge cases (zeros, masks), perfect prediction gives AbsRel = 0 and delta1 = 1.
- `tests/test_align.py`: a known affine transform of GT is recovered exactly.
- `tests/test_datasets.py`: shapes, dtypes, mask validity, depth ranges.
- Smoke test per model wrapper: one image, output shape and finiteness.

## 11. Rules for the agent

**Do**
- Read relevant files before editing; make minimal, focused changes.
- Respect the priority tiers in section 2.
- Ask before changing the protocol (section 5), metric definitions, splits, or the model list.
- Report results exactly as computed. If a number looks too good or too bad, investigate (alignment, masks, resizing, units) before reporting.
- Mark anything uncertain (license, checkpoint URL, expected score) as `UNVERIFIED`.
- Prefer free and open-source tools.

**Don't**
- Don't invent or recall benchmark numbers from memory. Published numbers may only be cited with a source and kept clearly separate from our measured results.
- Don't commit datasets, checkpoints, API keys, or large result files.
- Don't silently change alignment, crop, depth cap, or resolution settings.
- Don't compare models under different protocols in the same table.
- Don't delete or overwrite earlier results; write to a new timestamped folder.
- Don't install system-wide packages or touch GPU drivers without asking.

**System or terminal changes** (drivers, CUDA, system packages, environment fixes): first run a
command that checks the current state, then the change command, then a command that verifies the
updated state. Show all three.

## 12. Deliverables

1. Results table per dataset (models x metrics) with the alignment protocol stated.
2. Efficiency table (parameters, latency, memory).
3. Qualitative grid: input, GT, each model's depth map and error map, including failure cases.
4. Uncertainty plots (sparsification curves, correlation, calibration), if completed.
5. Short report (4-6 pages): method, results, analysis, limitations.
6. Repository with code, configs, tests, and a README that reproduces every table.

## 13. Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Dataset download/format problems | Start Day 1 with data; use the fallback subset |
| Alignment bugs give wrong numbers | Unit tests with known affine transforms; sanity checks |
| CUDA/PyTorch issues on the new GPU | Verify first; Kaggle as backup |
| Out of memory | fp16, smaller variants, lower batch size |
| Slow diffusion model | Subset of images, or drop it |
| Running out of time | Strict tiers; cut Stretch, then Extended |

## 14. Limitations to state in the report
- GT from Kinect/LiDAR has its own noise and missing regions.
- Zero-shot claims are limited by training/test data overlap.
- TTA variance captures only part of true uncertainty.
- Results depend on the specific checkpoints, resolutions, and preprocessing used.

## 15. Definition of done
- Core tables complete, reproducible, and sanity-checked.
- Every number states dataset, model variant, and alignment protocol.
- At least one non-obvious finding is analyzed with evidence.
- Limitations section written honestly.
