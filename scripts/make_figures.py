"""make_figures.py — qualitative grid: input | GT | DA2 | Zoe | DA2 error | Zoe error.

Picks sample images (including worst AbsRel failure cases) from per_image.csv
and renders a grid with depth colormaps and absolute error maps.

Usage:
    python scripts/make_figures.py --results results --out results/summary/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.align import align

logger = logging.getLogger("mde.make_figures")

METRIC_COLORMAP = "turbo"  # good for depth
ERROR_COLORMAP = "hot"


def _find_latest_run(results_dir: Path, model: str) -> Path:
    base = results_dir / "nyu" / model
    runs = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)
    if not runs:
        raise FileNotFoundError(f"No run dir found for {model}")
    return runs[0]


def _load_per_image(run_dir: Path, protocol: str) -> dict[str, dict]:
    csv_path = run_dir / "per_image.csv"
    rows = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["protocol"] == protocol:
                rows[row["image_id"]] = row
    return rows


def _colorize(arr: np.ndarray, vmin: float | None = None, vmax: float | None = None,
              cmap: str = METRIC_COLORMAP) -> np.ndarray:
    """Colorize a single-channel array to RGB using matplotlib colormap."""
    arr = np.asarray(arr, dtype=np.float32)
    valid = np.isfinite(arr)
    if vmin is None:
        vmin = float(np.percentile(arr[valid], 2)) if valid.any() else 0.0
    if vmax is None:
        vmax = float(np.percentile(arr[valid], 98)) if valid.any() else 1.0
    clipped = np.clip(arr, vmin, vmax)
    norm = (clipped - vmin) / (vmax - vmin + 1e-8)
    cmap_fn = plt.get_cmap(cmap)
    colored = cmap_fn(norm)[:, :, :3]  # drop alpha
    # Make invalid pixels black
    colored[~valid] = 0.0
    return colored


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Create qualitative grid figure")
    parser.add_argument("--results", default="results", help="results root directory")
    parser.add_argument("--out", default="results/summary/figures", help="output directory")
    parser.add_argument("--n-samples", type=int, default=4, help="number of sample rows")
    args = parser.parse_args()

    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    da2_run = _find_latest_run(results_dir, "depth_anything_v2_small")
    zoe_run = _find_latest_run(results_dir, "zoedepth_nk")

    da2_rows = _load_per_image(da2_run, "scale_shift")
    zoe_rows = _load_per_image(zoe_run, "scale_shift")

    # Load dataset for GT and images
    from src.datasets.nyu import build_loader

    loader = build_loader(
        root="data/nyu",
        split="val",
        depth_min=0.001,
        depth_max=10.0,
        depth_scale=0.001,
    )

    # Pick samples: some best, some worst by DA2 AbsRel
    absrels = [(iid, float(row["absrel"])) for iid, row in da2_rows.items()]
    absrels.sort(key=lambda x: x[1])
    best = [x[0] for x in absrels[:2]]
    worst = [x[0] for x in absrels[-2:]]
    sample_ids = best + worst

    n_rows = len(sample_ids)
    n_cols = 6  # input | GT | DA2 | Zoe | DA2 err | Zoe err

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.2, n_rows * 2.2))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Input RGB", "GT depth (m)", "DA2-Small (aligned)", "ZoeDepth-NK (aligned)",
                  "DA2 |error|", "ZoeDepth |error|"]

    all_errors: list[float] = []

    for r, iid in enumerate(sample_ids):
        # Find sample index in loader
        sample = None
        for i in range(len(loader)):
            s = loader[i]
            if s.meta["id"] == iid:
                sample = s
                break
        if sample is None:
            continue

        image = sample.image.numpy().transpose(1, 2, 0)  # (H,W,3) [0,1]
        gt = sample.gt_depth.numpy()  # (H,W) meters
        mask = sample.valid_mask.numpy()

        # Load cached predictions
        da2_npz = np.load(da2_run / "preds" / f"{iid}.npz")
        da2_pred = da2_npz["pred"].astype(np.float32).squeeze()

        zoe_npz = np.load(zoe_run / "preds" / f"{iid}.npz")
        zoe_pred = zoe_npz["pred"].astype(np.float32).squeeze()

        # Resize predictions to GT
        import cv2
        if da2_pred.shape != gt.shape:
            da2_pred = cv2.resize(da2_pred, (gt.shape[1], gt.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)
        if zoe_pred.shape != gt.shape:
            zoe_pred = cv2.resize(zoe_pred, (gt.shape[1], gt.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)

        # Align
        da2_aligned = align(da2_pred, gt, mask, depth_min=0.001, depth_max=10.0,
                            protocol="scale_shift", output_type="relative_disparity")
        zoe_aligned = align(zoe_pred, gt, mask, depth_min=0.001, depth_max=10.0,
                            protocol="scale_shift", output_type="metric_depth")

        da2_d = da2_aligned["aligned_depth"]
        zoe_d = zoe_aligned["aligned_depth"]

        # Error maps
        da2_err = np.abs(da2_d - gt) * mask
        zoe_err = np.abs(zoe_d - gt) * mask
        all_errors.extend([da2_err[mask].mean(), zoe_err[mask].mean()])

        # Row label
        absrel = da2_rows[iid]["absrel"]
        tag = "BEST" if iid in best else "WORST"

        # Colormap ranges
        gt_c = _colorize(gt, vmin=0.0, vmax=10.0)
        da2_c = _colorize(da2_d, vmin=0.0, vmax=10.0)
        zoe_c = _colorize(zoe_d, vmin=0.0, vmax=10.0)
        err_vmax = float(np.percentile(np.concatenate([da2_err[mask], zoe_err[mask]]), 95))
        da2_err_c = _colorize(da2_err, vmin=0.0, vmax=err_vmax, cmap=ERROR_COLORMAP)
        zoe_err_c = _colorize(zoe_err, vmin=0.0, vmax=err_vmax, cmap=ERROR_COLORMAP)

        panels = [image, gt_c, da2_c, zoe_c, da2_err_c, zoe_err_c]
        for c, (ax, panel) in enumerate(zip(axes[r], panels)):
            ax.imshow(panel)
            ax.set_axis_off()
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{iid[:12]}...\n{tag} AbsRel={absrel}", fontsize=8, rotation=0,
                              ha="right", va="center")

    plt.tight_layout()
    fig_path = out_dir / "nyu_qualitative_grid.png"
    plt.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Qualitative grid → %s (%d rows)", fig_path, n_rows)


if __name__ == "__main__":
    main()
