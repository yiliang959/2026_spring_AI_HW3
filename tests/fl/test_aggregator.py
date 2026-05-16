from __future__ import annotations

import pytest
import torch

from ai_rl.fl.aggregator import fed_avg, weighted_fed_avg


@pytest.mark.unit
def test_fed_avg_single_client() -> None:
    w = {"a": torch.tensor([1.0, 2.0])}
    assert torch.allclose(fed_avg([w])["a"], w["a"])


@pytest.mark.unit
def test_fed_avg_known_values() -> None:
    w1 = {"w": torch.tensor([1.0, 3.0])}
    w2 = {"w": torch.tensor([3.0, 1.0])}
    assert torch.allclose(fed_avg([w1, w2])["w"], torch.tensor([2.0, 2.0]))


@pytest.mark.unit
def test_fed_avg_three_clients() -> None:
    w1 = {"w": torch.tensor([0.0])}
    w2 = {"w": torch.tensor([3.0])}
    w3 = {"w": torch.tensor([6.0])}
    assert torch.allclose(fed_avg([w1, w2, w3])["w"], torch.tensor([3.0]))


@pytest.mark.unit
def test_fed_avg_preserves_dtype() -> None:
    w1 = {"w": torch.tensor([1.0], dtype=torch.float32)}
    w2 = {"w": torch.tensor([3.0], dtype=torch.float32)}
    assert fed_avg([w1, w2])["w"].dtype == torch.float32


@pytest.mark.unit
def test_fed_avg_empty_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        fed_avg([])


@pytest.mark.unit
def test_weighted_fed_avg_known_values() -> None:
    w1 = {"w": torch.tensor([0.0])}
    w2 = {"w": torch.tensor([4.0])}
    result = weighted_fed_avg([w1, w2], [0.75, 0.25])
    assert torch.allclose(result["w"], torch.tensor([1.0]))


@pytest.mark.unit
def test_weighted_fed_avg_matches_fed_avg_when_uniform() -> None:
    w1 = {"w": torch.tensor([1.0, 2.0])}
    w2 = {"w": torch.tensor([3.0, 4.0])}
    assert torch.allclose(fed_avg([w1, w2])["w"], weighted_fed_avg([w1, w2], [1.0, 1.0])["w"])


@pytest.mark.unit
def test_weighted_fed_avg_length_mismatch_raises() -> None:
    w = [{"w": torch.tensor([1.0])}]
    with pytest.raises(ValueError):
        weighted_fed_avg(w, [1.0, 2.0])
