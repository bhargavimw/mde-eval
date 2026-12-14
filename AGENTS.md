# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Gemini CLI, etc.) working in this repository.
**Read this file fully before making any change, then read `PLAN.md`** (operational plan, exit gates,
and the data-audit procedure). This file is the contract; `PLAN.md` is the procedure.

---

## 1. Project overview

A small, reproducible, **evaluation-only** benchmark that compares two open-weight monocular depth
estimation (MDE) models on single RGB images under one common protocol, then tests the probabilistic
question: **can a model tell us when its own depth prediction is wrong?**

Pretrained weights are used as-is. Never train or fine-tune unless the user explicitly asks.

### 1.1 Scope decisions (user-approved; do not expand silently)

| # | Decision | Status |
|---|---|---|
| S1 | **NYU Depth V2 only** (official 654-image test split). KITTI and drone imagery are out of scope (future work). | Confirmed |
| S2 | **Two models:** Depth Anything V2 Small (relative) + ZoeDepth NK (metric reference). MiDaS/DPT remains a *disabled* registry entry for optional add-back. | Confirmed (see PLAN.md §S2) |
| S3 | DA2 variant = **Small** (Apache-2.0). Base/Large are CC-BY-NC-4.0 and excluded. | Confirmed |

### 1.2 Research questions

Every piece of code should serve at least one of these.

1. **Accuracy:** how do the two models rank on NYU-654 under one stated protocol?
2. **Protocol sensitivity:** does the alignment choice (per-image scale+shift vs. median scaling) change the ordering?
3. **Robustness:** how does error grow under blur, noise, low light, and JPEG compression?
4. **Uncertainty:** does a cheap uncertainty signal correlate with real error, and is it calibrated?
5. **Efficiency:** what is the accuracy vs. latency/memory trade-off on an 8 GB consumer GPU?

### 1.3 Non-goals

Training or fine-tuning, video/temporal consistency, new architectures, additional datasets,
cross-domain (indoor→outdoor) generalization, and paid tools or APIs.
**Free and open-source tools and open-weight models only.**

---

## 2. Workstreams

Work proceeds in the order below because each stage depends on the outputs of the previous one.
Report to the user when each workstream is complete. Exit gates are defined in PLAN.md.

| # | Workstream | Content |
|---|---|---|
| 1 | **Core evaluation** | 2 models × NYU-654; 8 metrics; both alignment protocols; per-image CSVs; bootstrap CIs; efficiency table; qualitative grid |
| 2 | **Robustness** | Corruption study: 4 corruptions × 3 severities on a fixed subset |
| 3 | **Uncertainty and error analysis** | TTA variance, model disagreement, sparsification/AUSE, calibration, error stratification (H4); optional MiDaS add-back |

Do not begin a workstream until the previous one has passed its sanity gates (§10).

---

## 3. Models

| Registry name | Checkpoint | Output type | License | Role |
|---|---|---|---|---|
| `depth_anything_v2_small` | `depth-anything/Depth-Anything-V2-Small-hf` (HF `DepthAnythingForDepthEstimation`) | relative_disparity | Apache-2.0 (verified, official repo) | Strong, fast relative model |
| `zoedepth_nk` | `Intel/zoedepth-nyu-kitti` (HF `ZoeDepthForDepthEstimation`) | **metric_depth (m)** | MIT (isl-org/ZoeDepth repo); model-card tag `UNVERIFIED`, confirm on page | Metric reference. **Fine-tuned on NYU train: in-domain, NOT zero-shot** |
| `midas_dpt_large` *(disabled)* | `Intel/dpt-large` (HF `DPTForDepthEstimation`) | relative_disparity | MiDaS code MIT; card `UNVERIFIED` | Optional add-back after all workstreams complete |

Rules:

- Record per model in `configs/models.yaml`: name, variant, checkpoint repo id, license, output type
  (**metric_depth / relative_depth / relative_disparity**), input resolution, training-data notes.
- **Verify the exact checkpoint and license from the official page before enabling a model.** Never guess
  weight URLs. Anything unconfirmed is marked `UNVERIFIED` in the config and reported to the user.
- Use HF `transformers` (≥ 4.45 for DA2) for all wrappers: one dependency path, no `torch.hub`.
- **Label ZoeDepth as in-domain in every table, figure caption, and report sentence that compares it.**
  Zero-shot claims are limited by each model's training data; state the limitation and never imply more.

---

## 4. Dataset: NYU Depth V2 (official test split)

- Primary data: local extraction `nyu_depth_local/nyu-depth-cc93d94b` (RGB + depth **image pairs**,
  `nyu-depth.ndjson` index, produced by `scripts/extract_nyu.py`).
- **Hard gate before any evaluation:** prove the local frames map 1:1 onto the **official 654-image test
  split** (`splits.mat`, https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html). Mirror "test" splits are
  not necessarily the official split. Run `scripts/audit_nyu.py` and verify:
  - manifest contents and counts
  - frame identity mapping
  - depth encoding (uint16/float = usable; **uint8/colormap = visualization, not ground truth**)
  - units (m vs. mm)
  - RGB/depth geometry

  Procedure and decision branches: PLAN.md §0b.
- **Branch A** (verified mapping + metric GT): use the pairs; store the mapping and an explicit
  `depth_scale` in config.
  **Branch B** (anything unverified): download the official `nyu_depth_v2_labeled.mat` (~2.8 GB) +
  `splits.mat`; keep the local copy for qualitative use only.
- Data lives in `data/` and is **git-ignored**. Never commit raw data or weights. Record source,
  checksums, split file, units, and extraction date in `data/README.md`.
- Loader (`src/datasets/nyu.py`) returns
  `(image float32 [0,1] (3,H,W), gt_depth float32 m (H,W), valid_mask bool (H,W), meta)`.
  MAT v7.3 requires `h5py` and axis transposes (PLAN.md §0c); `splits.mat` indices are 1-based.
  Never infer depth units silently: `depth_scale` comes from config.
- Keep a fixed 50-image fallback subset (`fallback_50.json`, seed 0) for fast iteration.

---

## 5. Evaluation protocol (do not change silently)

### 5.1 Alignment

- **Metric models (ZoeDepth):** evaluate directly in meters with **no alignment**. Clamp predictions to the
  configured depth range before computing metrics and state the clamp.
- **Relative models (DA2):** per-image least-squares **scale and shift** fitted in the model's **native
  output space** (disparity). Target `t = 1/g` on valid pixels; closed-form solve of
  `min Σ(s·p + t₀ − t)²`; aligned depth `d = 1/max(s·p + t₀, ε)`; clamp to `[depth_min, depth_max]`.
- **Secondary protocol, median scaling:** scale only, fitted in native space,
  `s = median(target)/median(pred)`; convert disparity to depth by reciprocal afterwards; clamp.
- **Degenerate fits** (near-constant prediction): fall back to median scaling, log a warning, flag the image.
- Every reported number states its alignment protocol. Never mix protocols in one table without labels.

### 5.2 Masking, ranges, crops, resizing

- Evaluate only on pixels with valid GT: `isfinite(g) & (depth_min < g < depth_max)`.
- Config-driven, not hard-coded: NYU range `0.001–10 m`; default Eigen crop `[45:471, 41:601]` on 480×640
  (`crop: null` disables it; state the choice in the report).
- Resize **predictions** to GT resolution (bilinear). **Never resize GT.** Crops are coordinate
  selections applied identically to GT and prediction.

### 5.3 Metrics (`src/metrics.py`, unit-tested)

Per image on valid pixels (`d` = prediction, `g` = GT, meters):

| Metric | Definition |
|---|---|
| AbsRel | `mean(\|d−g\|/g)` |
| SqRel | `mean((d−g)²/g)` |
| RMSE | `sqrt(mean((d−g)²))` |
| RMSE(log) | `sqrt(mean((ln d−ln g)²))` |
| SILog | `100·sqrt(mean(e²)−λ·mean(e)²)`, `e = ln d−ln g`, **λ = 1.0 default** (`metrics.silog_lambda`; state λ in the report) |
| δ1 / δ2 / δ3 | `mean(max(d/g, g/d) < 1.25^k)` for k = 1, 2, 3 |

The aggregate is the unweighted mean over images (state this). **Save per-image values (CSV)** to support
paired comparisons and bootstrap CIs (10k resamples, seed 0, percentile 95%; paired draws for model differences).

### 5.4 Efficiency

Per model: parameter count (measured); latency in ms/image (10 warm-up images, ≥ 50 timed,
`torch.cuda.synchronize()` per call, report **median + p90**); peak GPU memory
(`reset_peak_memory_stats` / `max_memory_allocated`); input resolution; dtype; hardware string.

### 5.5 Robustness

Corruptions are applied to inputs only, on a fixed 100-image subset (seed 0), at 3 severities.
Constants live in `configs/corruptions.yaml`:

| Corruption | Severities |
|---|---|
| Gaussian noise (σ on [0,1]) | 0.01, 0.03, 0.06 |
| Motion blur (kernel, px) | 5, 9, 15 |
| Brightness (multiplier) | ×0.6, ×0.4, ×0.25 |
| JPEG (quality) | 60, 35, 15 |

Score with the primary protocol and report ΔAbsRel and Δδ1 versus clean, per model and severity.

### 5.6 Uncertainty (the probabilistic core)

- **TTA variance:** fixed 150-image subset (seed 0); variants {identity, hflip, scale 0.9, scale 1.1,
  brightness ±10%}. **Align each variant to GT first**, undo geometric transforms, then compute per-pixel
  variance of the aligned depth.
- **Model disagreement:** per-pixel `|d₁−d₂|` of the two aligned predictions (free from cache).
  Two models give a coarse proxy; label the limitation.
- **Evaluation:**
  - Spearman ρ(uncertainty, |error|) per image, then the mean
  - sparsification curves (remove the top fraction of uncertain pixels, f = 0→0.9) against an **oracle**
    (true-error ordering) and a **random** ordering
  - **AUSE** (normalized area between curves)
  - calibration plot (uncertainty deciles vs. observed mean |error|)
- **H4 analysis:** error stratified by GT distance bins and GT-gradient magnitude (boundary proxy).

---

## 6. Hypotheses (test them; do not assume them)

- **H1:** the DA2/Zoe ordering changes between scale+shift and median scaling. One pair only; narrow evidence, and say so.
- **H2:** the broad-trained model (DA2) degrades less under corruption than the NYU-fine-tuned one (Zoe). A two-regime contrast, not a trend.
- **H3:** TTA variance correlates positively with error but is poorly calibrated in absolute terms.
- **H4:** errors concentrate at boundaries, thin structures, reflective surfaces, and far range.

Report what is measured, even if it contradicts these. All conclusions are about **these two checkpoints**,
not MDE models in general.

---

## 7. Repository structure and architecture

```
.
├── AGENTS.md  README.md  PLAN.md      # contract, front page, operational plan
├── requirements.txt                   # pinned versions
├── configs/                           # eval.yaml, models.yaml, sweep.yaml, corruptions.yaml, uncertainty.yaml
├── data/                              # git-ignored; see data/README.md
├── checkpoints/                       # git-ignored (HF cache may live here)
├── src/
│   ├── datasets/nyu.py                # loader (branch A pairs / branch B mat)
│   ├── models/                        # base.py (interface), registry, one wrapper per model
│   ├── metrics.py  align.py           # pure numpy, unit-tested
│   ├── corruptions.py                 # robustness
│   ├── uncertainty.py                 # uncertainty
│   ├── evaluate.py                    # two-stage CLI: --stage predict | score
│   └── viz.py                         # depth colormaps, error maps, grids, plots
├── scripts/                           # audit_nyu.py, prepare_nyu.py, extract_nyu.py, run_sweep.py,
│                                      # rescore.py, make_tables.py, make_figures.py, run_uncertainty.py
├── tests/
├── results/                           # git-ignored raw outputs; small summaries committable
├── report/                            # report.md → PDF, figures
└── notebooks/                         # exploration only; the pipeline must not depend on them
```

### 7.1 Two-stage architecture (do not regress this)

`--stage predict` runs inference once and caches per-image native-space predictions (`float16 .npz`)
plus timing. `--stage score` computes alignment and metrics **from the cache**. Protocol fixes, λ changes,
CIs, and uncertainty analyses must never require re-running the GPU.

### 7.2 Common model interface

```python
class DepthModel:
    name: str
    output_type: Literal["metric_depth", "relative_depth", "relative_disparity"]

    def load(self, device: str, dtype: str) -> None: ...
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B,3,H,W) float in [0,1]. Returns (B,1,H,W) in the model's native output space."""
```

Model-specific preprocessing (normalization, resizing to multiples of 14 for DA2, etc.) lives **inside**
the wrapper. The registry is in `src/models/__init__.py`; disabled entries stay in `configs/models.yaml`.

### 7.3 Run artifacts

Every run writes `results/nyu/<model>/<timestamp>/` containing:

| File | Contents |
|---|---|
| `config_resolved.yaml` | Fully resolved config |
| `env.json` | Git hash, library versions, GPU, seed |
| `per_image.csv` | Metrics per protocol, valid_frac, align s/t, degenerate flag |
| `summary.json` | Means, n, protocol label |
| `preds/*.npz` | Cached native-space predictions |
| `timing.json` | Latency measurements |

---

## 8. Environment and compute

- Python 3.10+, isolated environment, pinned dependencies.
- Hardware: RTX 5050 (8 GB VRAM), 24 GB RAM. Fallback: Kaggle free GPU.
- **RTX 50-series is Blackwell (sm_120) and requires PyTorch ≥ 2.7 with CUDA 12.8 wheels (`cu128`).**
  Verify GPU and torch before any model work (commands in PLAN.md §0a).
- fp16 inference, but verify on 10 images that the fp16-vs-fp32 AbsRel shift is negligible (< ~1e-3);
  otherwise use fp32 and note it.
- Batch size 1–4 (config). Run models **sequentially** and free memory between them
  (`del model; torch.cuda.empty_cache()`). Expected peaks: DA2-S < 1 GB, Zoe ~3 GB.
- **System or terminal changes** (drivers, CUDA, system packages, environment fixes): give three commands,
  in order: (1) check current state, (2) make the change, (3) verify the new state.

---

## 9. Commands

Keep this section, the README, and the actual CLI in sync.

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Tests
pytest -q                                          # unit tests (fast, no GPU)
pytest -q -m slow                                  # wrapper smoke tests (GPU/network)

# Data
python scripts/audit_nyu.py --root nyu_depth_local/nyu-depth-cc93d94b --manifest nyu-depth.ndjson
python scripts/prepare_nyu.py --config configs/eval.yaml

# Core evaluation
python -m src.evaluate --model depth_anything_v2_small --dataset nyu --config configs/eval.yaml --stage predict
python -m src.evaluate --model depth_anything_v2_small --dataset nyu --config configs/eval.yaml --stage score
python scripts/run_sweep.py --config configs/sweep.yaml            # both models, both stages
python scripts/rescore.py --results results/ --alignment median_scale
python scripts/make_tables.py --results results/ --out results/summary/   # includes bootstrap CIs
python scripts/make_figures.py --results results/ --out report/figures/

# Robustness
python scripts/run_sweep.py --config configs/sweep.yaml --corruptions configs/corruptions.yaml

# Uncertainty
python scripts/run_uncertainty.py --config configs/uncertainty.yaml
```

`--max-images 50` selects the fallback subset for quick iteration.

---

## 10. Coding and testing conventions

### 10.1 Code style

- Type hints on public functions; short docstrings stating tensor shapes and units.
- All settings via config files or CLI flags; no magic numbers.
- Set and log seeds (`random`, `numpy`, `torch`). Use `logging`, not bare `print`, in library code.
- Never delete or overwrite earlier results; always write to a new timestamped folder.

### 10.2 Required tests

A change is not done until these pass:

| Test file | Coverage |
|---|---|
| `tests/test_metrics.py` | Hand-computed values on tiny arrays; masks; zeros/negatives via clamp; perfect prediction gives AbsRel = 0 and δ1 = 1; SILog of a perfectly scaled prediction = 0 (λ = 1) |
| `tests/test_align.py` | A known affine transform of GT disparity is recovered exactly (≤ 1e-6); median scaling recovers a known scale; the metric path is identity |
| `tests/test_datasets.py` | Shapes, dtypes, units, `depth_scale`, mask validity, depth ranges, 654 count, fallback-subset determinism |
| Wrapper smoke tests | One image gives (1,1,H,W), finite, plausible range, per enabled wrapper |

### 10.3 Sanity gates (before reporting any table; see PLAN.md §5)

- Tests are green.
- Five visual overlays line up.
- Zoe unaligned metrics are plausible in meters.
- The aligned-vs-unaligned gap is small for Zoe and large for DA2.
- No NaN/Inf; δ1 ≤ δ2 ≤ δ3.
- A 50-image spot check is consistent with the full run.

---

## 11. Rules for the agent

### Do

- Read relevant files before editing; make minimal, focused changes.
- Respect the scope decisions (§1) and the workstream order (§2).
- Ask before changing the protocol (§5), metric definitions, splits, crop/range/λ defaults, or the model list.
- Report results exactly as computed. Investigate suspicious numbers (alignment, masks, resizing, units)
  **before** reporting them.
- Mark anything uncertain (license, checkpoint, mapping) `UNVERIFIED` and tell the user.
- Stop and ask when blocked instead of inventing a workaround.

### Don't

- Don't invent or recall benchmark numbers from memory. Published numbers are allowed only with a source
  and must be kept clearly separate from our measured results.
- Don't commit datasets, checkpoints, API keys, or large result files.
- Don't silently change alignment, crop, depth range, resolution, or SILog λ.
- Don't compare models under different protocols in one table, or present ZoeDepth as zero-shot.
- Don't generalize two-model findings to "MDE models" without the scope caveat.
- Don't install system-wide packages or touch GPU drivers without asking.
- Don't download anything beyond what the user has explicitly authorized.

---

## 12. Deliverables

1. Core results table (2 models × 8 metrics) per alignment protocol, with bootstrap 95% CIs; protocol,
   crop, range, and λ stated in every caption.
2. Efficiency table (params, median/p90 latency, peak VRAM, resolution, hardware).
3. Robustness table/curves (ΔAbsRel, Δδ1 per corruption × severity).
4. Uncertainty plots (sparsification/AUSE, correlation, calibration).
5. Qualitative grid: input, GT, both models' depth and error maps, including at least 2 failure cases.
6. Short report (4–6 pages): method, results, H1–H4 verdicts, analysis, and honest limitations.
7. Repository with code, configs, tests, and a README that reproduces every table and figure.

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Local image pairs differ from the official 654 split | §4 hard gate; official labeled `.mat` + `splits.mat` fallback |
| Depth PNGs are 8-bit/colormap visualizations | Audit dtype/percentiles; use branch B |
| mm-vs-m units; MAT v7.3 axis order | Explicit `depth_scale`; h5py notes; visual gate |
| sm_120 / PyTorch mismatch | `cu128` wheels; verify first; Kaggle backup |
| Alignment bugs produce wrong numbers | Affine-recovery tests + sanity gates before reporting |
| OOM on 8 GB | fp16, batch size 1, sequential models |
| Two-model scope over-generalized | Mandatory caveat sentences; paired CIs |
| Re-running inference after protocol changes | Two-stage design: cached predictions make re-scoring cheap |

---

## 14. Limitations to state in the report

- Two checkpoints and one dataset; conclusions do not generalize to all MDE models.
- ZoeDepth-NK is fine-tuned on NYU train: an in-domain reference, not zero-shot.
- Kinect GT has its own noise and missing regions; zero-shot claims are limited by training/test overlap.
- TTA variance captures only part of true uncertainty; two-model disagreement is a coarse proxy.
- Results depend on the specific checkpoints, resolutions, preprocessing, crop, range, and λ used.

---

## 15. Definition of done

- All three workstreams are complete, reproducible, and sanity-checked.
- Every number states its dataset, model variant, and alignment protocol.
- At least one non-obvious finding is analyzed with evidence (H1–H4).
- Limitations are written honestly, including the reduced scope.
- `pytest -q` is green and the README reproduces every table and figure.

---

## 16. Decision log

- **Resolved:** S1 NYU-only; S2 two models (DA2-S + Zoe-NK); S3 DA2 Small; two-stage predict/score architecture.
- **Defaults (change only with user approval):** ZoeDepth NK variant; Eigen crop `[45:471, 41:601]`;
  SILog λ = 1.0; median scaling in native space; NYU range 0.001–10 m; subsets 50/100/150 (seed 0).
- **Open:** data branch A/B (pending audit output); order of the robustness and uncertainty workstreams
  (robustness first by default; swap only with user approval).
