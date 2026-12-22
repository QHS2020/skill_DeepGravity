"""DeepGravity network definition and checkpoint loading.

PyTorch port of ``NN_MultinomialRegression`` from the DeepGravity project
(Simini et al., "A Deep Gravity model for mobility flows generation", 2021,
https://github.com/scikit-mobility/DeepGravity).  The layer attribute names
(``linear1``..``linear15``, ``linear_out``) intentionally match the original
checkpoint's ``model_state_dict`` so it loads strictly.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

INPUT_DIM = 39
HIDDEN_DIM = 256

PACKAGE_DATA = Path(__file__).resolve().parent / "data"
DEFAULT_CHECKPOINT = PACKAGE_DATA / "model_DG_new_york.pt"
FEATURE_SCHEMA_PATH = PACKAGE_DATA / "feature_schema.json"


class DeepGravityNet(nn.Module):
    """15 hidden layers: 5x256, then 256->128 and 9x128, then 128->1."""

    def __init__(self, dim_input: int = INPUT_DIM, dim_hidden: int = HIDDEN_DIM) -> None:
        super().__init__()
        dims = [(dim_input, dim_hidden)] + [(dim_hidden, dim_hidden)] * 4
        dims += [(dim_hidden, dim_hidden // 2)] + [(dim_hidden // 2, dim_hidden // 2)] * 9
        for index, (in_features, out_features) in enumerate(dims, start=1):
            setattr(self, f"linear{index}", nn.Linear(in_features, out_features))
        self.linear_out = nn.Linear(dim_hidden // 2, 1)

    def forward(self, vx: torch.Tensor) -> torch.Tensor:
        # The original layers have Dropout(0.35) after each LeakyReLU; in eval()
        # mode dropout is the identity, so it is omitted from the inference graph.
        x = vx
        for index in range(1, 16):
            x = torch.nn.functional.leaky_relu(getattr(self, f"linear{index}")(x))
        return self.linear_out(x)


def load_model(
    checkpoint_path: str | Path | None = None,
    *,
    device: str | torch.device = "cpu",
) -> DeepGravityNet:
    """Load the DeepGravity checkpoint into a clean, eval-mode PyTorch module."""
    path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT
    if not path.is_file():
        raise FileNotFoundError(f"DeepGravity checkpoint not found: {path}")
    target = torch.device(device)
    model = DeepGravityNet()
    checkpoint = torch.load(str(path), map_location=target, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:  # pragma: no cover - plain state_dict files
        state = checkpoint
    model.load_state_dict(state, strict=True)
    model.to(target)
    model.eval()
    return model
