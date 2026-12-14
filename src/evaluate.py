"""Main evaluation loop — two-stage architecture (predict → score).

Stage 1 (predict): run inference once, cache per-image native-space predictions
(float16 .npz) + timing to results/<dataset>/<model>/<timestamp>/.

Stage 2 (score): compute alignment + metrics from cache — no GPU needed.
This means protocol fixes, lambda changes, bootstrap CIs, and uncertainty
analyses never require re-running the model.

CLI:
    python -m src.evaluate --model X --dataset nyu --config configs/eval.yaml \
        --stage predict     # GPU inference
    python -m src.evaluate --model X --dataset nyu --config configs/eval.yaml \
        --stage score       # CPU scoring from cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Ensure src is importable when run as `python -m src.evaluate`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.nyu import build_loader
from src.metrics import METRIC_FNS
from src.align import align
from src.models import get as get_model

logger = logging.getLogger("mde.evaluate")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _git_hash() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path.cwd()).decode().strip()
    except Exception:
        return "unknown"


def _env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        info["vram_total_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2
        )
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = "unknown"
    try:
        import numpy as np
        info["numpy"] = np.__version__
    except Exception:
        info["numpy"] = "unknown"
    return info


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _run_dir(results_dir: str, dataset: str, model: str) -> Path:
    d = Path(results_dir) / dataset / model / _timestamp()
    d.mkdir(parents=True, exist_ok=True)
    (d / "preds").mkdir(exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# stage 1: predict
# ---------------------------------------------------------------------------

def _stage_predict(
    cfg: dict[str, Any], model_name: str, dataset: str, max_images: int | None = None
) -> Path:
    run_dir = _run_dir(cfg["output_dir"], dataset, model_name)

    # Save resolved config + env
    (run_dir / "config_resolved.yaml").write_text(
        yaml.dump(cfg, default_flow_style=False, sort_keys=False)
    )
    (run_dir / "env.json").write_text(
        json.dumps({"git": _git_hash(), "env": _env_info()}, indent=2)
    )

    # Load model
    model_cls = get_model(model_name)
    model = model_cls()
    device = cfg["runtime"]["device"] if "runtime" in cfg else cfg.get("device", "cuda")
    dtype = cfg["runtime"]["dtype"] if "runtime" in cfg else cfg.get("dtype", "float16")
    model.load(device=device, dtype=dtype)

    # Load dataset
    ds_cfg = cfg["datasets"][dataset]
    loader = build_loader(
        root=ds_cfg["root"],
        split=ds_cfg.get("split", "val"),
        depth_min=ds_cfg["depth_min"],
        depth_max=ds_cfg["depth_max"],
        depth_scale=ds_cfg["depth_scale"],
        max_images=max_images or ds_cfg.get("max_images"),
    )

    batch_size = cfg["runtime"].get("batch_size", 1) if "runtime" in cfg else cfg.get("batch_size", 1)

    timing: dict[str, Any] = {"per_image": [], "summary": {}}
    warmup = cfg["efficiency"].get("warmup_iters", 10) if "efficiency" in cfg else 10

    model._model  # ensure loaded
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        # ---- Warm-up (not timed, predictions not saved) ----
        for i in range(min(warmup, len(loader))):
            sample = loader[i]
            img = sample.image.unsqueeze(0).to(device)
            _ = model.predict(img)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # ---- Timed run: all images, predictions cached ----
        for i in range(len(loader)):
            sample = loader[i]
            img = sample.image.unsqueeze(0).to(device)  # (1,3,H,W)

            t0 = time.perf_counter()
            pred = model.predict(img)  # (1,1,H,W) native space
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # Save native-space prediction as float16 npz
            pred_np = pred.detach().cpu().numpy().astype(np.float16)
            np.savez(run_dir / "preds" / f"{sample.meta['id']}.npz", pred=pred_np)

            timing["per_image"].append({
                "image_id": sample.meta["id"],
                "latency_ms": dt_ms,
            })

    # timing summary
    lats = [x["latency_ms"] for x in timing["per_image"]]
    if lats:
        timing["summary"] = {
            "n_timed": len(lats),
            "median_ms": float(np.median(lats)),
            "p90_ms": float(np.percentile(lats, 90)),
            "mean_ms": float(np.mean(lats)),
        }
    if torch.cuda.is_available():
        timing["summary"]["peak_vram_mb"] = float(
            torch.cuda.max_memory_allocated() / 1024 ** 2
        )

    timing["summary"]["num_parameters"] = model.num_parameters
    timing["summary"]["input_resolution"] = [loader[0].image.shape[1], loader[0].image.shape[2]]
    timing["summary"]["dtype"] = dtype
    timing["summary"]["device"] = device

    (run_dir / "timing.json").write_text(json.dumps(timing, indent=2))

    # cleanup
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("Predict stage complete: %d images → %s", len(lats), run_dir)
    return run_dir


# ---------------------------------------------------------------------------
# stage 2: score
# ---------------------------------------------------------------------------

def _stage_score(
    cfg: dict[str, Any], model_name: str, dataset: str, run_dir: Path | None = None
) -> Path:
    if run_dir is None:
        # find most recent run dir for this model
        base = Path(cfg["output_dir"]) / dataset / model_name
        runs = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)
        if not runs:
            raise FileNotFoundError(f"No predict run found for {model_name} on {dataset}")
        run_dir = runs[0]

    ds_cfg = cfg["datasets"][dataset]
    depth_min = ds_cfg["depth_min"]
    depth_max = ds_cfg["depth_max"]
    depth_scale = ds_cfg["depth_scale"]
    crop = ds_cfg.get("crop")  # [r1, r2, c1, c2] or None

    # Rebuild dataset (same ordering as predict)
    loader = build_loader(
        root=ds_cfg["root"],
        split=ds_cfg.get("split", "val"),
        depth_min=depth_min,
        depth_max=depth_max,
        depth_scale=depth_scale,
    )

    # Determine model output_type for alignment dispatch
    model_cls = get_model(model_name)
    output_type = model_cls.output_type

    results_per_protocol: dict[str, list[dict[str, Any]]] = {}

    for protocol in ["scale_shift", "median_scale"]:
        per_image_rows: list[dict[str, Any]] = []

        for i in range(len(loader)):
            sample = loader[i]
            gt = sample.gt_depth.numpy()          # (H,W) meters
            mask = sample.valid_mask.numpy()      # (H,W) bool

            # Apply crop to both GT and mask (never resize GT)
            if crop:
                r1, r2, c1, c2 = crop
                gt = gt[r1:r2, c1:c2]
                mask = mask[r1:r2, c1:c2]

            # Load cached prediction
            npz = np.load(run_dir / "preds" / f"{sample.meta['id']}.npz")
            pred = npz["pred"].astype(np.float32).squeeze()  # (H,W) native space

            # Resize prediction to GT resolution (bilinear), GT never resized
            if pred.shape != gt.shape:
                import cv2
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

            # Align
            aligned = align(
                pred, gt, mask,
                depth_min=depth_min, depth_max=depth_max,
                protocol=protocol,
                output_type=output_type,
            )
            d_aligned = aligned["aligned_depth"]

            # Valid mask after alignment (same as GT valid mask)
            valid = mask & np.isfinite(d_aligned)

            # Metrics
            row: dict[str, Any] = {
                "image_id": sample.meta["id"],
                "protocol": protocol,
            }
            metric_names = cfg["metrics"].get("names", list(METRIC_FNS.keys()))
            silog_lam = cfg["metrics"].get("silog_lambda", 1.0)
            for name in metric_names:
                fn = METRIC_FNS[name]
                if name == "silog":
                    row[name] = fn(d_aligned, gt, valid, lam=silog_lam)
                else:
                    row[name] = fn(d_aligned, gt, valid)
            row["valid_frac"] = float(np.mean(valid)) if valid.size else 0.0
            row["align_s"] = aligned["s"]
            row["align_t0"] = aligned["t0"]
            row["degenerate"] = aligned["degenerate"]
            per_image_rows.append(row)

        results_per_protocol[protocol] = per_image_rows

    # Write per-image CSV
    import csv
    all_rows = []
    for proto, rows in results_per_protocol.items():
        all_rows.extend(rows)

    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(run_dir / "per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    # Aggregate summary
    summary: dict[str, Any] = {
        "dataset": dataset,
        "model": model_name,
        "output_type": output_type,
        "n_images": len(loader),
        "depth_min": depth_min,
        "depth_max": depth_max,
        "crop": crop,
    }
    for proto, rows in results_per_protocol.items():
        proto_summary: dict[str, Any] = {"protocol": proto, "n": len(rows)}
        for name in METRIC_FNS:
            vals = [r[name] for r in rows if not np.isnan(r[name])]
            if vals:
                proto_summary[f"mean_{name}"] = float(np.mean(vals))
        summary[proto] = proto_summary

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Score stage complete → %s/summary.json", run_dir)
    return run_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="MDE evaluation (two-stage: predict | score)")
    parser.add_argument("--model", required=True, help="model name (configs/models.yaml)")
    parser.add_argument("--dataset", required=True, help="dataset name (configs/eval.yaml)")
    parser.add_argument("--config", default="configs/eval.yaml", help="eval config YAML")
    parser.add_argument("--stage", choices=["predict", "score"], required=True,
                        help="predict: GPU inference + cache; score: metrics from cache")
    parser.add_argument("--max-images", type=int, default=None,
                        help="override max_images (e.g. 50 for fallback subset)")
    args = parser.parse_args()

    cfg = _load_config(args.config)

    if args.stage == "predict":
        _stage_predict(cfg, args.model, args.dataset, max_images=args.max_images)
    else:
        _stage_score(cfg, args.model, args.dataset)


if __name__ == "__main__":
    main()
