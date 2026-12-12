"""Main evaluation loop.

Runs a model over a dataset, aligns predictions, computes per-image metrics,
and writes results to ``results/<dataset>/<model>/<timestamp>/`` with the
resolved config, git commit hash, library versions, per-image metrics (CSV),
and an aggregate summary (JSON).
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a depth model on a dataset")
    parser.add_argument("--model", required=True, help="model name (as in configs/eval.yaml)")
    parser.add_argument("--dataset", required=True, help="dataset name (as in configs/eval.yaml)")
    parser.add_argument("--config", default="configs/eval.yaml", help="path to eval config YAML")
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
