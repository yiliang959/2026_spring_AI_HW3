"""Utilities for extracting CNN encoder weights from pretrained SB3 / CleanRL models.

SB3 stores models as .zip archives containing policy.pth (PyTorch state dict).
CleanRL models follow the same layout when uploaded to HuggingFace via cleanrl-utils.

Key remapping
-------------
SB3 NatureCNN keys:            → MsPacmanCNN keys:
  features_extractor.cnn.0.*      _cnn.0.*
  features_extractor.cnn.2.*      _cnn.2.*
  features_extractor.cnn.4.*      _cnn.4.*
  features_extractor.linear.0.*   _linear.0.*
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import torch


# SB3 DQN policy.pth key prefix → project MsPacmanCNN prefix
# Verified key format: q_net.features_extractor.cnn.{0,2,4}.* and q_net.features_extractor.linear.0.*
_SB3_TO_PROJECT: list[tuple[str, str]] = [
    ("q_net.features_extractor.cnn.", "_cnn."),
    ("q_net.features_extractor.linear.", "_linear."),
    # Fallback for older SB3 versions without q_net prefix
    ("features_extractor.cnn.", "_cnn."),
    ("features_extractor.linear.", "_linear."),
]

# CleanRL Network key prefix → project MsPacmanCNN prefix
# CleanRL typically names layers: network.0, network.2, network.4 (conv), network.7 (linear)
_CLEANRL_TO_PROJECT: list[tuple[str, str]] = [
    ("network.0.", "_cnn.0."),
    ("network.2.", "_cnn.2."),
    ("network.4.", "_cnn.4."),
    ("network.7.", "_linear.0."),
]


def _remap_keys(
    state_dict: dict[str, torch.Tensor],
    remap_rules: list[tuple[str, str]],
    strip_prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Apply prefix remap rules and return only keys that matched at least one rule."""
    result: dict[str, torch.Tensor] = {}
    for orig_key, tensor in state_dict.items():
        key = orig_key
        if strip_prefix and key.startswith(strip_prefix):
            key = key[len(strip_prefix):]
        for src_prefix, dst_prefix in remap_rules:
            if key.startswith(src_prefix):
                new_key = dst_prefix + key[len(src_prefix):]
                result[new_key] = tensor
                break
    return result


def extract_sb3_cnn_weights(model_zip: str | Path) -> dict[str, torch.Tensor]:
    """Load an SB3 .zip archive and return remapped MsPacmanCNN-compatible weights.

    Args:
        model_zip: Path to the SB3 .zip file (e.g. data/pretrained/mspacman.zip).

    Returns:
        State-dict fragment with keys matching MsPacmanCNN (_cnn.*, _linear.*).
    """
    model_zip = Path(model_zip)
    if not model_zip.exists():
        raise FileNotFoundError(f"Pretrained model not found: {model_zip}")

    with zipfile.ZipFile(model_zip) as zf:
        names = zf.namelist()
        # SB3 uses 'policy.pth' inside the zip
        pth_name = next((n for n in names if n.endswith("policy.pth")), None)
        if pth_name is None:
            raise ValueError(f"Cannot find policy.pth in {model_zip}. Contents: {names}")
        with zf.open(pth_name) as f:
            raw = io.BytesIO(f.read())
            state_dict: dict[str, torch.Tensor] = torch.load(raw, map_location="cpu", weights_only=True)

    # SB3 policy state dict has a top-level "policy" prefix for some versions
    if any(k.startswith("policy.") for k in state_dict):
        state_dict = {k[len("policy."):]: v for k, v in state_dict.items() if k.startswith("policy.")}

    cnn_weights = _remap_keys(state_dict, _SB3_TO_PROJECT)
    if not cnn_weights:
        raise ValueError(
            "SB3 key remapping produced no matches. "
            f"Sample keys: {list(state_dict.keys())[:10]}"
        )
    return cnn_weights


def extract_cleanrl_cnn_weights(model_path: str | Path) -> dict[str, torch.Tensor]:
    """Load a CleanRL model and return remapped MsPacmanCNN weights.

    Handles both a raw .pth state dict (adhisetiawan/Qbert-v5 style) and a
    .zip archive that wraps the weights.

    Args:
        model_path: Path to the CleanRL .pth or .zip file.

    Returns:
        State-dict fragment with keys matching MsPacmanCNN (_cnn.*, _linear.*).
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Pretrained model not found: {model_path}")

    if model_path.suffix == ".zip":
        with zipfile.ZipFile(model_path) as zf:
            names = zf.namelist()
            pth_name = next(
                (n for n in names if n.endswith(".pth") or n.endswith(".pt") or n.endswith(".cleanrl_model")),
                None,
            )
            if pth_name is None:
                raise ValueError(f"Cannot find model weights in {model_path}. Contents: {names}")
            with zf.open(pth_name) as f:
                state_dict = torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=True)
    else:
        # Raw .pth — direct state dict (e.g. adhisetiawan/Qbert-v5)
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)

    cnn_weights = _remap_keys(state_dict, _CLEANRL_TO_PROJECT)
    if not cnn_weights:
        # Fallback: try SB3 layout (some CleanRL HF uploads use SB3 format)
        cnn_weights = _remap_keys(state_dict, _SB3_TO_PROJECT)
    if not cnn_weights:
        raise ValueError(
            "CleanRL key remapping produced no matches. "
            f"Sample keys: {list(state_dict.keys())[:10]}"
        )
    return cnn_weights


def save_cnn_weights(weights: dict[str, torch.Tensor], out_path: str | Path) -> None:
    """Save remapped CNN weights to a .pt file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out_path)
    print(f"[pretrained] CNN weights saved to {out_path} ({len(weights)} tensors)")


def load_cnn_weights(weight_path: str | Path) -> dict[str, torch.Tensor]:
    """Load previously saved CNN weights from a .pt file."""
    return torch.load(Path(weight_path), map_location="cpu", weights_only=True)
