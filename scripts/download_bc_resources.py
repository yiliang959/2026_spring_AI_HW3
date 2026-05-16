"""Download JAT dataset episodes and SB3/CleanRL pretrained models for BC initialization."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np


# Maps friendly game name → HuggingFace JAT subset name
JAT_SUBSETS: dict[str, str] = {
    "mspacman": "atari-mspacman",
    "qbert": "atari-qbert",
    "venture": "atari-venture",
}

# Pretrained model repos on HuggingFace (only where a usable pretrained exists)
# Each entry: game → (repo_id, remote_filename, local_suffix)
#   local_suffix: extension used when saving to data/pretrained/{game}{suffix}
PRETRAINED_REPOS: dict[str, tuple[str, str, str]] = {
    # SB3 model — packed as a .zip archive containing policy.pth inside
    "mspacman": ("sb3/dqn-MsPacmanNoFrameskip-v4", "dqn-MsPacmanNoFrameskip-v4.zip", ".zip"),
    # CleanRL model — single raw .pth state dict (no zip wrapper)
    "qbert": ("adhisetiawan/Qbert-v5", "Qbert-v5.pth", ".pth"),
}


def _download_jat(game: str, out_dir: Path) -> None:
    try:
        from datasets import load_dataset  # type: ignore[import]
    except ImportError as e:
        raise SystemExit("datasets library not installed — run: pip install datasets") from e

    subset = JAT_SUBSETS[game]
    print(f"[JAT] Downloading {subset} ...")
    ds = load_dataset("jat-project/jat-dataset", subset, trust_remote_code=True)

    save_dir = out_dir / "jat" / game
    save_dir.mkdir(parents=True, exist_ok=True)

    # Persist as parquet for fast reloading; also dump schema info
    ds.save_to_disk(str(save_dir))

    # Print schema for verification
    split = "train" if "train" in ds else list(ds.keys())[0]
    sample = ds[split][0]
    print(f"[JAT] {game} schema:")
    for k, v in sample.items():
        arr = np.array(v)
        print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}")

    schema_path = save_dir / "schema.json"
    schema: dict[str, dict] = {}
    for k, v in sample.items():
        arr = np.array(v)
        schema[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    schema_path.write_text(json.dumps(schema, indent=2))
    print(f"[JAT] Saved to {save_dir} (schema: {schema_path})")


def _download_pretrained(game: str, out_dir: Path) -> None:
    if game not in PRETRAINED_REPOS:
        print(f"[pretrained] No pretrained model available for {game}, skipping.")
        return

    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import]
    except ImportError as e:
        raise SystemExit("huggingface_hub not installed — run: pip install huggingface_hub") from e

    repo_id, filename, suffix = PRETRAINED_REPOS[game]
    save_dir = out_dir / "pretrained"
    save_dir.mkdir(parents=True, exist_ok=True)
    dest = save_dir / f"{game}{suffix}"

    if dest.exists():
        print(f"[pretrained] {dest} already exists, skipping download.")
        return

    print(f"[pretrained] Downloading {repo_id}/{filename} ...")
    local_path = hf_hub_download(repo_id=repo_id, filename=filename)

    import shutil
    shutil.copy(local_path, dest)
    print(f"[pretrained] Saved to {dest}")

    if suffix == ".zip":
        with zipfile.ZipFile(dest) as zf:
            names = zf.namelist()
        print(f"[pretrained] Zip contents: {names}")
    else:
        import torch
        sd = torch.load(dest, map_location="cpu", weights_only=True)
        print(f"[pretrained] State dict keys ({len(sd)}): {list(sd.keys())[:8]} ...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BC resources (JAT dataset + pretrained models)")
    parser.add_argument(
        "--games",
        nargs="+",
        choices=list(JAT_SUBSETS.keys()),
        default=list(JAT_SUBSETS.keys()),
        help="Which games to download (default: all three)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root directory to save downloads",
    )
    parser.add_argument(
        "--skip-jat",
        action="store_true",
        help="Skip JAT dataset download",
    )
    parser.add_argument(
        "--skip-pretrained",
        action="store_true",
        help="Skip pretrained model download",
    )
    args = parser.parse_args()

    for game in args.games:
        print(f"\n=== {game.upper()} ===")
        if not args.skip_jat:
            _download_jat(game, args.data_dir)
        if not args.skip_pretrained:
            _download_pretrained(game, args.data_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
