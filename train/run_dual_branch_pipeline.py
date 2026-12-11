"""Thin wrapper delegating to canonical single-source trainer `train.cache_and_train_all.main()`."""
from __future__ import annotations

import json
from pathlib import Path


def run_dual_branch_pipeline(manifest_csv: Path, models_dir: Path, eval_dir: Path) -> dict:
    from train.cache_and_train_all import main as _train_main

    _train_main()
    return json.loads((eval_dir / "dual_branch_results.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_dual_branch_pipeline(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval",
    )
