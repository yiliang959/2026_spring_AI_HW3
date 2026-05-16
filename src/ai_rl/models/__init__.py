"""Neural network architectures."""

from ai_rl.models.atari_cnn import MsPacmanCNN
from ai_rl.models.temporal_cnn import TemporalCNNEncoder

__all__ = ["MsPacmanCNN", "TemporalCNNEncoder"]

# Re-export weight utilities so callers can do:
#   from ai_rl.models import extract_sb3_cnn_weights, save_cnn_weights
from ai_rl.utils.pretrained import (  # noqa: E402
    extract_cleanrl_cnn_weights,
    extract_sb3_cnn_weights,
    load_cnn_weights,
    save_cnn_weights,
)

__all__ += [
    "extract_sb3_cnn_weights",
    "extract_cleanrl_cnn_weights",
    "save_cnn_weights",
    "load_cnn_weights",
]

from ai_rl.models.dueling_head import DuelingCnnPolicy, DuelingQNetwork  # noqa: E402

__all__ += ["DuelingQNetwork", "DuelingCnnPolicy"]
