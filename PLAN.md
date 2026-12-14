# MDE Benchmark — Project & Implementation Plan (v2: NYU-only, 2 models)

**Project:** Benchmarking Monocular Depth Estimation Models: Accuracy, Robustness, and Uncertainty.
**Mode:** evaluation-only (pretrained weights, no training). **Time budget:** ~2 days. **Hardware:** RTX 5050 (8 GB VRAM), 24 GB RAM.
**Governing doc:** `AGENTS.md` (protocol, rules). This plan operationalizes it under the reduced scope below.

## Scope decisions (user-approved deviations from AGENTS.md)

| # | Decision | Status |
|---|---|---|
| S1 | **Dataset: NYU Depth V2 only** (local `nyu-depth` extraction, verified against the official 654-image test split). KITTI and drone images are **out of scope** → future work. | Confirmed by user |
| S2 | **Models: 2 instead of 3.** Recommended pair: **Depth Anything V2 Small** (relative, Apache-2.0 — already confirmed) + **ZoeDepth NK** (metric reference). MiDaS/DPT dropped. | Pair recommended below — swap is one config entry + one wrapper |
| S3 | DA2 variant = **Small** (Apache-2.0; Base/Large are CC-BY-NC-4.0, excluded). | Confirmed by user |

**Why this pair:** it preserves the scientifically load-bearing contrast — *relative-disparity vs. metric* output (the alignment-protocol question H1 lives on this contrast), and *broad-training vs. NYU-fine-tuned* (the robustness question H2). MiDaS DPT-Large is the oldest/weakest of the three and adds the least per GPU-hour. Keeping the wrapper registry generic means MiDaS (or DA2-Base) can be added later in ~1 h if time remains.

**Consequences of 2 models (state honestly in the report):**
- H1 (ranking flips between protocols) tests exactly **one pair** — evidence is narrower.
- H2 compares two training regimes, not a trend.
- Model-disagreement uncertainty from 2 models is a coarse proxy (|d₁−d₂| of aligned depths).
- All conclusions are about *these two checkpoints*, not "MDE models in general".
- **Upside:** ~2 h saved on Day 1 → Core finishes a day early → **both robustness (Extended) and uncertainty (Stretch) become realistic** within the 2-day limit.

---

## 0. Current state & assumptions

| Item | State |
|---|---|
| Repo scaffold (`src/`, `configs/`, `tests/`, `scripts/`, …) | Exists (folders created) |
| `README.md`, `AGENTS.md`, `requirements.txt` | Exist |
| NYU data | Extracted at `MDE/nyu_depth_local/nyu-depth-cc93d94b` via `extract.py` + `nyu-depth.ndjson` index. **Confirmed: RGB + depth image pairs** (not the official `.mat`) |
| Model wrappers, metrics, alignment, eval loop | **Not implemented yet** |
| GPU/PyTorch compatibility (RTX 5050 = Blackwell, sm_120) | **Unverified — first task of Day 1** |

**⚠ Critical unknown (Risk #1):** the folder name and `.ndjson` manifest suggest a Hugging Face-style mirror, and mirrors often use *custom* train/val splits. **No number is trustworthy until the local frames are proven to map onto the official 654-image test split.** Phase 0 has a hard gate for this.

Remaining defaults (chosen so work can start; all configurable):
- D2: ZoeDepth **NK** (`Intel/zoedepth-nyu-kitti`). Fine-tuned on NYU train → **in-domain metric reference, not zero-shot**; label this in every table/report. (`Intel/zoedepth-nyu` is an alternative variant.)
- D3: NYU eval uses the common Eigen crop `[45:471, 41:601]` on 480×640 GT (configurable; `crop: null` disables). State the choice in the report.
- D4: SILog λ = 1.0 (pure variance of log-error), configurable; state λ in the report.
- D5: Median scaling fitted **in the model's native output space** (ratio of medians), consistent with AGENTS §5.1.

---

## 1. Scope & definition of done

**Core (must finish Day 1):** 2 models × NYU-654, 8 metrics, both alignment protocols, per-image CSVs, efficiency table, qualitative grid, sanity-checked.
**Extended (Day 2):** corruption robustness — 4 corruptions × 3 severities × 2 models on a fixed subset.
**Stretch (Day 2, now realistic):** TTA-variance uncertainty, sparsification/AUSE, calibration, 2-model disagreement, error-stratification analysis (H4). Marigold: out of scope.

Done = every table states dataset + model variant + alignment protocol; tests green; results reproducible from README; ≥1 non-obvious finding analyzed; honest limitations section (incl. the 2-model scope).

---

## 2. Phase 0 — Environment & data audit (Day 1, ~1.5 h)

### 0a. GPU + PyTorch verification (do this first)
RTX 50-series (sm_120) needs PyTorch ≥ 2.7 built for CUDA 12.8 (`cu128` wheels).

```bash
nvidia-smi
python - <<'EOF'
import torch
print("torch:", torch.__version__, "| cuda build:", torch.version.cuda)
print("available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "| capability:", torch.cuda.get_device_capability(0))
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    print("fp16 matmul OK:", (x @ x).float().mean().item())
EOF
```
If capability is `(12, 0)` and matmul fails → `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`, then re-run the check (check → change → verify, per AGENTS §11). Fallback: Kaggle free GPU.

### 0b. Data audit (hard gate) — image-pair edition
The local copy is **RGB + depth image pairs** with an `.ndjson` index. Answer 5 questions before using it:

1. **Manifest:** what does one `nyu-depth.ndjson` record contain (paths, split tag, scene/frame id, depth units)? How many records, and is there a `test` split of exactly **654**?
2. **Identity:** do filenames/ids map to official NYU frames (e.g. `bedroom_0001`, raw-synced frame numbers, or labeled-mat indices)? A mirror's "test" split is **not necessarily** the official Eigen 654.
3. **Depth encoding:** uint16 grayscale (likely mm or custom scale) vs float TIFF/EXR (likely m) vs **uint8 / colormap PNG → visualization, NOT ground truth → unusable**.
4. **Units & range:** percentiles: max ≈ 10 → m; ≈ 10 000 → mm; ≈ 255/65535 with flat histogram → suspect normalized/visualization.
5. **Geometry:** RGB and depth same resolution (640×480)? Any mismatch?

```bash
python - <<'EOF'
import pathlib, json, collections
root = pathlib.Path("nyu_depth_local/nyu-depth-cc93d94b")
exts = collections.Counter(p.suffix.lower() for p in root.rglob("*") if p.is_file())
print("file types:", exts.most_common(15))
for p in list(root.rglob("*"))[:20]: print(p)
nd = pathlib.Path("nyu-depth.ndjson")
if nd.exists():
    lines = nd.read_text().splitlines()
    print("ndjson records:", len(lines)); print("first record:", lines[0][:500])
# depth encoding sniff (adjust to one depth file found above)
import numpy as np
from PIL import Image
depth_files = [p for p in root.rglob("*") if p.suffix.lower() in (".png",".tiff",".exr") and "depth" in p.name.lower()]
if depth_files:
    a = np.array(Image.open(depth_files[0]))
    print("depth file:", depth_files[0], "| dtype:", a.dtype, "| shape:", a.shape)
    print("percentiles:", np.percentile(a, [0, 25, 50, 75, 99, 100]))
EOF
```

Then fetch the **official split** (tiny file, always required):
- `splits.mat` from https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html → `test` = 654 one-based indices into the 1449 labeled frames.

**Decision branch:**
- **A — pairs map 1:1 onto the official 654 test indices** (via manifest ids/filenames) **and depth is real metric GT:** build `data/nyu/` around the pairs; store the explicit mapping + `depth_scale` (mm→m etc.) in config; verify count == 654; done.
- **B — mapping unclear, custom split, 8-bit/colormap depth, or wrong units:** do **not** guess. Download the official **labeled dataset** `nyu_depth_v2_labeled.mat` (~2.8 GB, dense GT in meters, 1449 frames) + `splits.mat`; keep the local copy for qualitative use only. Given the mirror-style naming, **budget for branch B by default** and start the download early (runs while Phase 1 is coded).

### 0c. Canonical data layout (git-ignored)
```
data/
├── README.md            # source URLs, checksums, split file, extraction date, units, depth_scale
└── nyu/
    ├── (verified image pairs + mapping)  # branch A
    ├── nyu_depth_v2_labeled.mat          # branch B
    ├── splits.mat                        # official test indices (always)
    ├── test_indices.json                 # resolved 0-based indices + frame names (654)
    └── fallback_50.json                  # fixed 50-image subset (seed 0)
```
Move/symlink `nyu_depth_local/` under `data/` (raw extraction untouched); `extract.py` → `scripts/extract_nyu.py`; keep `nyu-depth.ndjson` as provenance next to `data/README.md`. `.gitignore`: `data/`, `checkpoints/`, `results/`, `nyu_depth_local/`.

**Loader notes (`src/datasets/nyu.py`):**
- **Branch A (image pairs):** RGB → float32 [0,1]; decode depth with explicit `depth_scale` from config (e.g. `1/1000` for uint16 mm) — never infer units silently; assert uint16/float dtype, reject uint8; pairs come from the verified mapping file, not directory order.
- **Branch B (official mat):** v7.3 format → **h5py, not `scipy.io.loadmat`**. Column-major: `images` reads `(3,640,480,1449)`, `depths` `(640,480,1449)` → transpose to `(N,480,640,3)` uint8 and `(N,480,640)` float32 meters. `splits.mat` → scipy, 1-based → subtract 1.
- Interface: `__getitem__ → (image float32 [0,1] (3,H,W), gt_depth float32 m (H,W), valid_mask bool (H,W), meta)`; `valid = isfinite(g) & (g > depth_min) & (g < depth_max)`.
- Log per-image valid-pixel fraction (Kinect holes expected; sudden drop = bug).

**Exit gate Phase 0:** GPU matmul OK; 654 test frames verified vs official split; loader correct on 3 spot-checked frames; `data/README.md` written.

---

## 3. Phase 1 — Protocol core: metrics, alignment, configs, tests (~1.75 h)

### 3.1 `src/metrics.py` (pure numpy, no torch dependency)
Per image, valid pixels only; `d` = prediction (m), `g` = GT (m):

| Metric | Formula |
|---|---|
| AbsRel | `mean(|d−g| / g)` |
| SqRel | `mean((d−g)² / g)` |
| RMSE | `sqrt(mean((d−g)²))` |
| RMSE(log) | `sqrt(mean((ln d − ln g)²))` |
| SILog | `100 · sqrt(mean(e²) − λ·mean(e)²)`, `e = ln d − ln g`, λ=1.0 (D4) |
| δ1/δ2/δ3 | `mean(max(d/g, g/d) < 1.25^k)`, k=1,2,3 |

Aggregate = unweighted mean over images (state this). **Save per-image values to CSV** (paired tests + bootstrap CIs).

### 3.2 `src/align.py`
- **Scale+shift (primary), fitted in native output space** (AGENTS §5.1):
  - `relative_disparity` (DA2): target `t = 1/g` on valid pixels; closed-form least squares `min Σ(s·p + t₀ − t)²`; aligned depth `d = 1 / max(s·p + t₀, ε)`; clamp `[depth_min, depth_max]`.
  - `relative_depth`: same fit against `g` directly (path kept for future models).
  - Degenerate (near-constant prediction): fall back to median scaling, log warning, flag image in CSV.
- **Median scaling (secondary, scale-only, native space, D5):** `s = median(target)/median(pred)`; no shift; disparity → depth via reciprocal; clamp.
- **`metric_depth` (ZoeDepth): no alignment**; clamp predictions to `[depth_min, depth_max]` (state the clamp). Its aligned-vs-unaligned gap is a built-in sanity signal.
- ε, clamps, protocol names from config; every result row carries its protocol label.

### 3.3 Masking / crop / resize (AGENTS §5.2)
Valid mask from GT only; crop (D3) applied identically to GT and prediction; **predictions resized to GT resolution (bilinear), GT never resized**; caps from config (NYU `0.001–10 m`).

### 3.4 Config schema (`configs/eval.yaml`)
```yaml
seed: 0
dataset:
  name: nyu
  root: data/nyu
  depth_min: 0.001
  depth_max: 10.0
  depth_scale: 1.0             # branch A: e.g. 0.001 for uint16 mm
  crop: [45, 471, 41, 601]     # null disables (D3)
  max_images: null             # 50 → fallback subset
runtime: {device: cuda, dtype: float16, batch_size: 1}
alignment: {primary: scale_shift, secondary: median_scale, eps: 1.0e-6}
metrics: {silog_lambda: 1.0}
output: {save_predictions: true, save_per_image: true}
```
`configs/models.yaml` — registry with **two active entries** (`depth_anything_v2_small`, `zoedepth_nk`) + one **disabled** entry (`midas_dpt_large`, kept for optional add-back): repo id, variant, output_type, license, training-data notes, input resolution. Later: `configs/corruptions.yaml`, `configs/sweep.yaml`.

### 3.5 Tests (write **before** wrappers; all must pass)
- `test_metrics.py`: hand-computed 2×2 cases; perfect prediction → AbsRel=0, δ1=1; masks exclude invalid pixels; clamp handles zeros/negatives; SILog of perfectly-scaled prediction = 0 (λ=1).
- `test_align.py`: known affine of GT disparity recovered exactly (s, t within 1e-6); median scaling recovers known scale; metric path is identity.
- `test_datasets.py`: shapes/dtypes/units; depth range; 654 count; fallback subset determinism; `depth_scale` applied.

**Exit gate Phase 1:** `pytest -q` green; affine recovered exactly.

---

## 4. Phase 2 — Model wrappers (~1.75 h)

Common interface (AGENTS §7): `load(device, dtype)`, `predict((B,3,H,W) in [0,1]) → (B,1,H,W)` in **native space**; preprocessing inside the wrapper. Registry in `src/models/__init__.py`. Both via HF `transformers` (≥ 4.45 for DA2; pin recent) — one dependency path, no torch.hub.

| Wrapper | Checkpoint (verified) | Output space | Params (measure at runtime) | License | Caveat |
|---|---|---|---|---|---|
| `depth_anything_v2_small` | `depth-anything/Depth-Anything-V2-Small-hf` (`DepthAnythingForDepthEstimation`) | relative_disparity | ~24.8 M | **Apache-2.0** (Small only) | Broad mixed training; overlap limits zero-shot claims |
| `zoedepth_nk` | `Intel/zoedepth-nyu-kitti` (`ZoeDepthForDepthEstimation`) | **metric_depth (m)** | measure | isl-org/ZoeDepth repo MIT; card tag `UNVERIFIED` — check page | **Fine-tuned on NYU train → in-domain reference, not zero-shot** |
| `midas_dpt_large` *(disabled, optional add-back)* | `Intel/dpt-large` (`DPTForDepthEstimation`) | relative_disparity | ~343 M (estimate) | MiDaS code MIT; card `UNVERIFIED` | Classic baseline; add only if time remains |

Sources: DA2 license split — https://github.com/DepthAnything/Depth-Anything-V2 ; cards: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf , https://huggingface.co/Intel/zoedepth-nyu-kitti , https://huggingface.co/Intel/dpt-large , https://huggingface.co/docs/transformers/en/model_doc/zoedepth . Resolve remaining `UNVERIFIED` tags from the model pages when downloading weights; record in `configs/models.yaml`.

**Wrapper specifics**
- DA2: DINOv2 backbone → input multiple of **14**; use 518×518; record effective resolution.
- ZoeDepth: returns meters; keep its own preprocessing; **never** run its output through scale+shift.
- fp16 via `model.to(dtype)`; verify on 10 images that fp16-vs-fp32 AbsRel shift < ~1e-3, else fp32 + note.
- 8 GB plan: sequential models, batch 1–4, `del model; torch.cuda.empty_cache()` between. Expected peaks: DA2-S < 1 GB, Zoe ~3 GB — ample headroom with only two models.

**Smoke test per wrapper** (`tests/test_models_smoke.py`, marked slow/network): one image → `(1,1,H,W)`, finite, plausible range; ZoeDepth mean depth in a plausible indoor meter range (sanity heuristic, not a literature number).

**Exit gate Phase 2:** 2 smoke tests pass on GPU; licenses/checkpoints recorded; no `UNVERIFIED` left in active configs.

---

## 5. Phase 3 — Eval loop & run artifacts (~1.5 h run time for 2 models)

**Two-stage design (key decision): cache predictions, score offline.**
1. `python -m src.evaluate --model X --dataset nyu --config configs/eval.yaml --stage predict` → inference once, save per-image native predictions (`float16 .npz`) + timing.
2. `--stage score` (or `scripts/rescore.py`) → both alignment protocols + metrics from cache.
Why: protocol fixes, λ changes, bootstrap CIs, and uncertainty analysis never re-run the GPU.

**Per-run folder (AGENTS §10):** `results/nyu/<model>/<timestamp>/`
```
config_resolved.yaml   env.json (git hash, torch/transformers versions, GPU, seed)
per_image.csv          # image_id, protocol, abs_rel, sq_rel, rmse, rmse_log, silog, d1, d2, d3, valid_frac, align_s, align_t, degenerate_flag
summary.json           # mean metrics per protocol + n_images + protocol label
preds/*.npz            # native-space predictions (git-ignored)
timing.json
```
- Seeds set+logged (`random`, `numpy`, `torch`); `logging` not `print`; never overwrite old runs.
- Latency: 10 warm-up images, ≥50 timed, `torch.cuda.synchronize()` per call; report **median + p90** ms/image at recorded resolution; peak VRAM via `reset_peak_memory_stats()` / `max_memory_allocated()`.
- `scripts/run_sweep.py --config configs/sweep.yaml`: sequential models + memory cleanup; `--max-images 50` for the fallback subset.

**Sanity gates before believing the Core table:**
1. Unit tests green; perfect-prediction + affine-recovery pass.
2. Visual: 5 random overlays (input / GT / aligned pred / abs-error) — structure must line up (catches transposes, flips, mm-vs-m).
3. ZoeDepth **unaligned** metrics plausible in meters; small aligned-vs-unaligned gap for Zoe, large for DA2 (expected pattern).
4. No NaN/Inf; valid fractions consistent; δ1 ≤ δ2 ≤ δ3; 50-image subset roughly consistent with full run.
5. Suspicious numbers → investigate alignment/mask/units **before** reporting.

**Exit gate Phase 3 / END-OF-DAY-1 CHECKPOINT:** complete Core table (2 models × 8 metrics × scale+shift), per-image CSVs, sanity gates passed. **If not reached → cut Stretch first, then Extended.**

---

## 6. Phase 4 — Finish Core (pulled into Day 1 evening, ~1.5 h)

- Median-scaling table for DA2 (Zoe unchanged, labeled **metric/no-alignment** in both tables).
- **H1 test (one pair):** paired per-image comparison of DA2 vs Zoe under both protocols; does the ordering flip? Report honestly even with a single pair.
- Bootstrap 95% CIs: resample 654 per-image values (10k draws, seed 0), percentile CIs; **paired** bootstrap for the DA2−Zoe difference (same resampled indices for both).
- Efficiency table (2 rows): params, median/p90 latency, peak VRAM, input resolution, dtype, hardware.
- `scripts/make_tables.py` → Markdown/CSV into `results/summary/` (committable); every caption states dataset, variant, protocol, crop, cap, λ.
- Qualitative grid (`src/viz.py`): rows = scenes (incl. ≥2 failure cases: thin structures, mirrors, far range); cols = input | GT | DA2 depth | Zoe depth | DA2 error | Zoe error. Pick failures by worst per-image AbsRel from CSVs.

---

## 7. Extended — Robustness (Day 2 morning, ~2.5 h)

`src/corruptions.py`, inputs only, fixed 100-image subset (seed 0), 3 severities, constants in `configs/corruptions.yaml`:

| Corruption | s1 | s2 | s3 |
|---|---|---|---|
| Gaussian noise (σ on [0,1]) | 0.01 | 0.03 | 0.06 |
| Motion blur (kernel px) | 5 | 9 | 15 |
| Brightness (multiplier) | 0.6 | 0.4 | 0.25 |
| JPEG (quality) | 60 | 35 | 15 |

Predict on corrupted inputs → score with **primary** protocol (Zoe: metric path). Report ΔAbsRel and Δδ1 vs clean per model/severity. **H2 with two models:** does broad-trained DA2 degrade less than NYU-fine-tuned Zoe? A contrast, not a trend — say so.
Compute: 2 × 4 × 3 × 100 = **2.4k inferences ≈ 25–35 min** on the 5050; cut to 50 images if slow.

---

## 8. Stretch — Uncertainty (Day 2 afternoon, now realistic, ~2.5 h)

`src/uncertainty.py`, reusing cached predictions:
1. **TTA variance:** fixed 150-image subset (seed 0); variants {identity, hflip, scale 0.9, scale 1.1, brightness ±10%}; **align each variant to GT first** (removes scale/shift nuisance), un-flip/un-scale, per-pixel variance of aligned depth. 2 × 5 × 150 = 1.5k inferences ≈ 15–25 min.
2. **Model disagreement:** per-pixel |d_DA2 − d_Zoe| of aligned depths — free from cache. Coarse with 2 models; label the limitation.
3. **Evaluation:** Spearman ρ(uncertainty, |error|) per image → mean; **sparsification curves** (remove top-fraction uncertain pixels, f = 0→0.9, recompute AbsRel) vs **oracle** (true-error ordering) and **random**; **AUSE** = normalized area between curves; **calibration**: uncertainty deciles vs observed mean |error| (reliability plot). Test **H3**.
4. **H4 cheap analysis:** error stratified by GT distance bins and GT-gradient magnitude (boundary proxy) — pure numpy on cache, ~30 min, high report value.

---

## 9. Report & deliverables (Day 2 evening, ~2.5 h)

`report/report.md` (→ PDF, 4–6 pp): protocol (alignment math, crop, caps, λ, resize) → Core tables + CIs + H1 → efficiency (accuracy-vs-latency) → robustness/H2 → uncertainty/H3 → H4 error analysis → qualitative grid incl. failures → **limitations**: 2-model scope (conclusions about these checkpoints only), ZoeDepth in-domain, Kinect GT noise, training-overlap limits on zero-shot claims, TTA captures partial uncertainty, checkpoint/resolution dependence.
`README.md`: exact command per table/figure. Deliverables = AGENTS §12 adapted to 2 models; done-criteria = §15.

---

## 10. Timeline & kill criteria

| When | Task | Exit gate |
|---|---|---|
| D1 0:00–0:30 | GPU/torch verify; repo audit | fp16 matmul on GPU OK |
| D1 0:30–1:30 | Data audit + split verification + loader + fallback-50 | 654 frames verified vs official split |
| D1 1:30–3:15 | metrics + align + configs + tests | pytest green, affine recovered |
| D1 3:15–5:00 | 2 wrappers + smoke + fp16 check | smoke tests pass, licenses recorded |
| D1 5:00–6:30 | Full 654 × 2 models (predict + score) | per-image CSVs exist |
| D1 6:30–7:30 | Core table v1 + sanity gates | **Checkpoint: Core table or cut Stretch/Extended** |
| D1 7:30–9:00 | Median-scaling table, bootstrap CIs, efficiency, H1 | **Core fully done by end of Day 1** |
| D2 0:00–2:30 | Robustness (Extended) | degradation table + H2 verdict |
| D2 2:30–5:00 | Uncertainty (Stretch): TTA, disagreement, AUSE, calibration | ρ/AUSE table + curves + H3 verdict |
| D2 5:00–6:00 | Qualitative grid + failure cases + H4 analysis | figures done |
| D2 6:00–8:30 | Report + README reproduction steps | deliverables checklist |
| D2 8:30–9:00 | Buffer / optional MiDaS add-back only if everything is done | — |

Cut order (never from the top): MiDaS add-back → H4 extras → uncertainty → robustness. Uncertainty may be swapped ahead of robustness if the probabilistic question is the priority — user decision.

---

## 11. Risks & fallbacks

| Risk | Likelihood | Mitigation |
|---|---|---|
| **Local image pairs ≠ official 654 test split** | High (mirror naming, custom splits common) | Phase 0 hard gate; fall back to official labeled `.mat` (2.8 GB) + `splits.mat` |
| Depth PNGs are 8-bit/colormap visualizations, not GT | Medium | audit dtype + percentiles; branch B if so |
| Depth units mm vs m | Medium | audit percentiles; explicit `depth_scale`; unit test |
| MAT v7.3 / axis-order bugs (branch B) | Medium | h5py + transpose notes; visual overlay gate |
| sm_120 unsupported by installed torch | Medium | cu128 wheels; verify-first commands; Kaggle fallback |
| ZoeDepth "zero-shot" misclaim | — | label in-domain everywhere |
| 2-model scope over-generalized in conclusions | — | explicit limitation statements; CIs + paired tests; optional MiDaS add-back |
| 8 GB OOM | Low | sequential, fp16, batch 1 |
| Alignment bug → wrong numbers | Medium | affine-recovery test + sanity gates before reporting |
| Time overrun | Low–Medium | tier cuts; cached predictions make re-scoring cheap |

---

## 12. Open decisions

1. ~~DA2 variant~~ → **RESOLVED: Small.**
2. ~~Model count / dataset scope~~ → **RESOLVED: 2 models, NYU only.** Recommended pair DA2-S + ZoeDepth-NK (§S2) — flag if you'd rather have DA2-S + MiDaS.
3. **D2** ZoeDepth NK (default) vs NYU-only variant.
4. **D3** Eigen crop on (default) vs off.
5. **D4** SILog λ = 1.0 (default) vs 0.85 — state either way.
6. **Day-2 order:** robustness first (default) vs uncertainty first.
7. **Data branch A/B** — format confirmed (image pairs); split membership + depth encoding resolved by the Phase 0 audit.

## 13. Immediate next actions

1. Run the two Phase 0 audit snippets in `MDE/`; paste outputs → resolves the data branch.
2. Verify GPU/torch; fix to cu128 if needed.
3. Scaffold Phase 1 (`metrics.py`, `align.py`, configs, tests) — no GPU needed.
4. Download `splits.mat` (+ labeled `.mat` if branch B) while coding.
5. Implement the 2 wrappers, smoke-test, launch the full Day-1 run.