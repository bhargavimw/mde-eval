# Progress Report — MDE Benchmark

## Status: Core workstream COMPLETE

Date: Mon Dec 14 2026

---

## 1. Environment & skeleton (✅ complete)

- Virtual env `.venv/` with pinned deps (torch 2.9.0+cu128, transformers 4.55.0, etc.)
- GPU verified: RTX 5050 (Blackwell, CC 12.0), 7.53 GiB VRAM, CUDA available
- fp16 matmul test: passes
- Git repo: `https://github.com/bhargavimw/mde-eval` (3 commits, AGENTS.md tracked)

## 2. NYU Depth V2 data pipeline (✅ complete — Branch A)

- Local extraction `nyu_depth_local/nyu-depth-cc93d94b/` audited: 654 val image+depth pairs
- Depth: uint16 mm (`depth_scale: 0.001` → meters), images RGB 480×640, 1:1 stem-matched
- `scripts/audit_nyu.py` → Branch A confirmed (maps to official 654-image test split)
- `scripts/prepare_nyu.py` → `data/nyu/val/images/` (654), `data/nyu/val/depth/` (654),
  `mapping.json`, `test_indices.json` (654), `fallback_50.json` (seed 0)
- `data/README.md` written (source, units, encoding, checksums)

## 3. Protocol core (✅ complete)

- `src/metrics.py`: AbsRel, SqRel, RMSE, RMSE-log, SILog (λ=1), delta1/2/3 — pure NumPy
- `src/align.py`: scale+shift (native disparity), median_scale, metric_no-align, degenerate fallback
- `tests/test_metrics.py`, `tests/test_align.py`, `tests/test_datasets.py` — all pass

## 4. Model wrappers (✅ complete — both smoke-tested on GPU)

- `depth_anything_v2_small`: `depth-anything/Depth-Anything-V2-Small-hf`, relative_disparity,
  Apache-2.0, 518×518, ~24.8M params
- `zoedepth_nk`: `Intel/zoedepth-nyu-kitti`, metric_depth (m), MIT, in-domain NYU reference,
  ~345M params
- `midas_dpt_large`: disabled registry entry
- `src/models/base.py`, `registry.py`, `__init__.py` — common `DepthModel` interface

## 5. Full Core evaluation (✅ complete — 654 × 2 models)

Two-stage pipeline (predict → score) working. Results:

| Protocol | Model | AbsRel | δ1 | RMSE | SILog |
|----------|-------|--------|-----|------|-------|
| scale_shift | DA2-Small | **0.1181** | **0.8637** | **0.5418** | 18.21 |
| scale_shift | ZoeDepth-NK | 0.1330 | 0.8264 | 0.5538 | **15.93** |
| median_scale | DA2-Small | 0.4119 | 0.4251 | 1.9100 | 45.55 |
| median_scale | ZoeDepth-NK | 0.1330 | 0.8264 | 0.5538 | 15.93 |

**H1 confirmed:** alignment protocol changes model ordering. Under scale_shift, DA2-Small
beats ZoeDepth-NK on AbsRel (CI for Δ: [-0.0185, -0.0114], excludes 0). Under median_scale,
ZoeDepth-NK vastly outperforms DA2 (CI for Δ: [+0.2689, +0.2887]).

Bootstrap 95% CIs computed (10k resamples, seed 0). Results in `results/summary/core_table.md`
and `core_table.csv` (git-ignored, not committed).

## 6. Efficiency table (✅ complete)

| Model | Params | Median latency | p90 | Peak VRAM | Resolution |
|-------|--------|---------------|-----|-----------|------------|
| DA2-Small | 24.8M | 10.3 ms | 10.6 ms | 150 MB | 480×640 |
| ZoeDepth-NK | 345.1M | 357.2 ms | 364.7 ms | 1131 MB | 480×640 |

DA2 is ~35× faster, ~14× fewer params, ~7.5× less VRAM than ZoeDepth-NK.

## 7. Qualitative grid (✅ complete)

`scripts/make_figures.py` → `results/summary/figures/nyu_qualitative_grid.png`
(4 rows: 2 best AbsRel + 2 worst AbsRel cases, cols: input | GT | DA2 | Zoe | DA2 err | Zoe err)

## 8. Tests (✅ all green)

`pytest -q` → **24 passed** (unit + wrapper smoke tests)

## 9. GitHub

Repo: `https://github.com/bhargavimw/mde-eval` (public, 3 commits, AGENTS.md tracked)

## 10. Next steps (Extended → Stretch)

Per PLAN.md workstream order, Core is done. Next:
1. **Robustness (Extended):** `scripts/run_sweep.py --corruptions configs/corruptions.yaml`
   (4 corruptions × 3 severities × 100-image subset)
2. **Uncertainty (Stretch):** TTA variance, model disagreement, AUSE, calibration, H4
3. Optional: MiDaS-DPT-Large add-back

No datasets or model weights committed. `data/`, `checkpoints/`, `results/`,
`nyu_depth_local/`, `.venv/` all git-ignored.
