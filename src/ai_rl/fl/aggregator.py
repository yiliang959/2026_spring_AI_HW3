"""FedAvg aggregation for CNN encoder weights.

McMahan et al. (2017) Communication-Efficient Learning of Deep Networks from
Decentralized Data. Accumulation is done in float32 for numerical stability,
then cast back to the source dtype.
"""

from __future__ import annotations

import torch


def fed_avg(weights_list: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Compute a uniform average of encoder weight dicts across clients."""
    if not weights_list:
        raise ValueError("weights_list must be non-empty")
    n = len(weights_list)
    result: dict[str, torch.Tensor] = {}
    for key in weights_list[0]:
        stacked = torch.stack([w[key].float() for w in weights_list], dim=0)
        result[key] = (stacked.sum(dim=0) / n).to(weights_list[0][key].dtype)
    return result


def weighted_fed_avg(
    weights_list: list[dict[str, torch.Tensor]],
    weights: list[float],
) -> dict[str, torch.Tensor]:
    """Compute a weighted average of encoder weight dicts for non-uniform clients."""
    if len(weights_list) != len(weights):
        raise ValueError("weights_list and weights must have the same length")
    total = sum(weights)
    if total == 0:
        raise ValueError("Sum of weights must be positive")
    norm = [w / total for w in weights]
    result: dict[str, torch.Tensor] = {}
    for key in weights_list[0]:
        stacked = torch.stack([w[key].float() for w in weights_list], dim=0)
        coeff = torch.tensor(norm, dtype=torch.float32).view(
            -1, *([1] * (stacked.dim() - 1))
        )
        result[key] = (stacked * coeff).sum(dim=0).to(weights_list[0][key].dtype)
    return result
