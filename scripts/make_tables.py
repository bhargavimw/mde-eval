"""make_tables.py — Core results table + bootstrap CIs + efficiency table.

Reads per_image.csv and timing.json from results/nyu/<model>/<timestamp>/
and writes Markdown/CSV tables to results/summary/.

Bootstrap: 10k resamples, seed 0, percentile 95% CI; paired draws for
model differences (same resampled indices for both models).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger("mde.make_tables")

METRICS = ["absrel", "sqrel", "rmse", "rmse_log", "silog", "delta1", "delta2", "delta3"]
N_BOOT = 10_000
BOOT_SEED = 0


def _find_latest_run(results_dir: Path, model: str) -> Path:
    base = results_dir / "nyu" / model
    runs = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)
    if not runs:
        raise FileNotFoundError(f"No run dir found for {model}")
    return runs[0]


def _load_per_image(run_dir: Path) -> dict[str, dict[str, float]]:
    """Load per_image.csv → {image_id: {metric: value}} per protocol."""
    csv_path = run_dir / "per_image.csv"
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    # Group by protocol
    protocols: dict[str, dict[str, dict[str, float]]] = {}
    for row in rows:
        proto = row["protocol"]
        iid = row["image_id"]
        protocols.setdefault(proto, {})
        metrics = {m: float(row[m]) for m in METRICS if m in row and row[m] != ""}
        protocols[proto][iid] = metrics
    return protocols


def _bootstrap_ci(
    values1: np.ndarray, values2: np.ndarray | None, metric: str, n_boot: int, seed: int
) -> dict[str, float | tuple[float, float]]:
    """Percentile bootstrap CI for mean difference (paired) or single mean."""
    rng = np.random.default_rng(seed)
    n = len(values1)

    # Single-model mean CI
    boot_means = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means.append(np.mean(values1[idx]))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    result: dict[str, float | tuple[float, float]] = {
        "mean": float(np.mean(values1)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }

    # Paired difference CI (model1 - model2)
    if values2 is not None:
        diff_means = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            d1 = np.mean(values1[idx])
            d2 = np.mean(values2[idx])
            diff_means.append(d1 - d2)
        dlo, dhi = np.percentile(diff_means, [2.5, 97.5])
        result["diff_mean"] = float(np.mean(values1 - values2))
        result["diff_ci_lo"] = float(dlo)
        result["diff_ci_hi"] = float(dhi)

    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build Core results tables with bootstrap CIs")
    parser.add_argument("--results", default="results", help="results root directory")
    parser.add_argument("--out", default="results/summary", help="output directory")
    args = parser.parse_args()

    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load both models' per-image data
    da2_run = _find_latest_run(results_dir, "depth_anything_v2_small")
    zoe_run = _find_latest_run(results_dir, "zoedepth_nk")

    da2_protocols = _load_per_image(da2_run)
    zoe_protocols = _load_per_image(zoe_run)

    # Load timing data
    with open(da2_run / "timing.json") as f:
        da2_timing = json.load(f)
    with open(zoe_run / "timing.json") as f:
        zoe_timing = json.load(f)

    # Load timing summary for params
    da2_params = da2_timing["summary"].get("num_parameters", 0)
    zoe_params = zoe_timing["summary"].get("num_parameters", 0)

    # Build markdown table
    lines: list[str] = []
    lines.append("# Core Results — NYU Depth V2 (654-image test split)")
    lines.append("")
    lines.append(f"- **Depth range:** 0.001–10 m  |  **Eigen crop:** [45:471, 41:601]  |  **SILog λ:** 1.0")
    lines.append(f"- **Aggregate:** unweighted mean over images  |  **Bootstrap:** {N_BOOT:,} resamples, seed {BOOT_SEED}, 95% percentile CI")
    lines.append(f"- **ZoeDepth-NK:** fine-tuned on NYU train → **in-domain reference, not zero-shot**")
    lines.append("")

    # Per protocol table
    for proto in ["scale_shift", "median_scale"]:
        lines.append(f"## {proto.replace('_', ' ').title()} alignment")
        lines.append("")
        lines.append("| Metric | DA2-Small (rel. disparity) | ZoeDepth-NK (metric) | Δ (DA2 − Zoe) | 95% CI Δ |")
        lines.append("|--------|---------------------------|----------------------|---------------|----------|")

        for metric in METRICS:
            da2_vals = np.array([row[metric] for row in da2_protocols[proto].values() if not np.isnan(row[metric])])
            zoe_vals = np.array([row[metric] for row in zoe_protocols[proto].values() if not np.isnan(row[metric])])

            ci = _bootstrap_ci(da2_vals, zoe_vals, metric, N_BOOT, BOOT_SEED)

            # Format: lower is better for error metrics, higher for delta
            da2_str = f"{ci['mean']:.4f} [{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}]"
            zoe_ci = _bootstrap_ci(zoe_vals, None, metric, N_BOOT, BOOT_SEED)
            zoe_str = f"{zoe_ci['mean']:.4f} [{zoe_ci['ci_lo']:.4f}, {zoe_ci['ci_hi']:.4f}]"

            diff_mean = ci.get("diff_mean", 0.0)
            diff_lo = ci.get("diff_ci_lo", 0.0)
            diff_hi = ci.get("diff_ci_hi", 0.0)
            diff_str = f"{diff_mean:+.4f}"
            ci_str = f"[{diff_lo:+.4f}, {diff_hi:+.4f}]"

            lines.append(f"| {metric.upper()} | {da2_str} | {zoe_str} | {diff_str} | {ci_str} |")

        lines.append("")
        lines.append(f"*n = {len(da2_vals)} images per model*")
        lines.append("")

    # Efficiency table
    lines.append("## Efficiency (RTX 5050, 8 GB VRAM)")
    lines.append("")
    lines.append("| Model | Params (M) | Median latency (ms) | p90 latency (ms) | Peak VRAM (MB) | Resolution | Dtype |")
    lines.append("|-------|------------|---------------------|------------------|----------------|------------|-------|")

    for model_name, timing, params in [
        ("DA2-Small", da2_timing, da2_params),
        ("ZoeDepth-NK", zoe_timing, zoe_params),
    ]:
        s = timing["summary"]
        lines.append(
            f"| {model_name} | {params / 1e6:.1f} | {s['median_ms']:.1f} | {s['p90_ms']:.1f} | "
            f"{s.get('peak_vram_mb', 0):.0f} | {s.get('input_resolution', ['?', '?'])[0]}×{s.get('input_resolution', ['?', '?'])[1]} | {s.get('dtype', '?')} |"
        )

    lines.append("")
    lines.append("> ZoeDepth-NK is fine-tuned on NYU Depth V2 train — results are in-domain, not zero-shot.")

    # Write markdown
    md_path = out_dir / "core_table.md"
    md_path.write_text("\n".join(lines))
    logger.info("Core table → %s", md_path)

    # Write CSV
    csv_path = out_dir / "core_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "metric", "da2_mean", "da2_ci_lo", "da2_ci_hi",
                     "zoe_mean", "zoe_ci_lo", "zoe_ci_hi",
                     "diff_mean", "diff_ci_lo", "diff_ci_hi"])
        for proto in ["scale_shift", "median_scale"]:
            for metric in METRICS:
                da2_vals = np.array([row[metric] for row in da2_protocols[proto].values() if not np.isnan(row[metric])])
                zoe_vals = np.array([row[metric] for row in zoe_protocols[proto].values() if not np.isnan(row[metric])])
                ci = _bootstrap_ci(da2_vals, zoe_vals, metric, N_BOOT, BOOT_SEED)
                zoe_ci = _bootstrap_ci(zoe_vals, None, metric, N_BOOT, BOOT_SEED)
                w.writerow([
                    proto, metric,
                    f"{ci['mean']:.6f}", f"{ci['ci_lo']:.6f}", f"{ci['ci_hi']:.6f}",
                    f"{zoe_ci['mean']:.6f}", f"{zoe_ci['ci_lo']:.6f}", f"{zoe_ci['ci_hi']:.6f}",
                    f"{ci.get('diff_mean', 0.0):.6f}",
                    f"{ci.get('diff_ci_lo', 0.0):.6f}",
                    f"{ci.get('diff_ci_hi', 0.0):.6f}",
                ])
    logger.info("Core table CSV → %s", csv_path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
