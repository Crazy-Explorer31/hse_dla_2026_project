import torch
from torch import nn


class Log1p(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        return torch.log1p(spectrogram)
