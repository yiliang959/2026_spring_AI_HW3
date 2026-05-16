from __future__ import annotations

import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from ai_rl.agents.fed_dqn import FedDuelingDQN
from ai_rl.envs.atari import make_atari_env
from ai_rl.models.atari_cnn import MsPacmanCNN
from ai_rl.models.dueling_head import DuelingCnnPolicy, DuelingQNetwork

_POLICY_KWARGS = {
    "features_extractor_class": MsPacmanCNN,
    "features_extractor_kwargs": {"features_dim": 512},
    "net_arch": [],
}
_DQN_KWARGS = dict(
    policy_kwargs=_POLICY_KWARGS,
    buffer_size=500,
    learning_starts=100,
    verbose=0,
)


@pytest.fixture(scope="module")
def two_clients():
    env_q = DummyVecEnv([lambda: make_atari_env("ALE/Qbert-v5", n_stack=4)])
    env_v = DummyVecEnv([lambda: make_atari_env("ALE/Venture-v5", n_stack=4)])
    cq = FedDuelingDQN("CnnPolicy", env_q, **_DQN_KWARGS)
    cv = FedDuelingDQN("CnnPolicy", env_v, **_DQN_KWARGS)
    yield cq, cv
    env_q.close()
    env_v.close()


@pytest.mark.unit
def test_uses_dueling_policy(two_clients) -> None:
    cq, cv = two_clients
    assert isinstance(cq.policy, DuelingCnnPolicy)
    assert isinstance(cv.policy, DuelingCnnPolicy)


@pytest.mark.unit
def test_q_net_is_dueling(two_clients) -> None:
    cq, _ = two_clients
    assert isinstance(cq.policy.q_net, DuelingQNetwork)
    assert isinstance(cq.policy.q_net_target, DuelingQNetwork)


@pytest.mark.unit
def test_get_set_encoder_weights_roundtrip(two_clients) -> None:
    cq, cv = two_clients
    original = cq.get_encoder_weights()
    cv.set_encoder_weights(original)
    retrieved = cv.get_encoder_weights()
    for key in original:
        assert torch.allclose(original[key], retrieved[key]), f"Mismatch at {key}"


@pytest.mark.unit
def test_set_encoder_updates_target_network(two_clients) -> None:
    cq, cv = two_clients
    weights = cq.get_encoder_weights()
    cv.set_encoder_weights(weights)
    target_sd = {
        k: v.cpu() for k, v in cv.policy.q_net_target.features_extractor.state_dict().items()
    }
    for key in weights:
        assert torch.allclose(weights[key], target_sd[key]), f"Target mismatch at {key}"


@pytest.mark.unit
def test_weight_isolation_between_clients(two_clients) -> None:
    cq, cv = two_clients
    weights = cq.get_encoder_weights()
    cv.set_encoder_weights(weights)
    # Mutate cq encoder in-place; cv must be unaffected
    with torch.no_grad():
        for p in cq.policy.q_net.features_extractor.parameters():
            p.add_(1.0)
    for key in weights:
        current_v = cv.policy.q_net.features_extractor.state_dict()[key].cpu()
        assert torch.allclose(weights[key], current_v), f"Isolation violated at {key}"


@pytest.mark.unit
def test_different_action_spaces(two_clients) -> None:
    cq, cv = two_clients
    adv_q = cq.policy.q_net.advantage_stream[-1]
    adv_v = cv.policy.q_net.advantage_stream[-1]
    assert adv_q.out_features == int(cq.action_space.n)
    assert adv_v.out_features == int(cv.action_space.n)
    assert adv_q.out_features != adv_v.out_features
