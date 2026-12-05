import math
import torch
from torch import nn
from torch.nn import functional as F

# Sinusoidal Time Embedding
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        # t sha[e: [B] -> [B, dim]
        half  = self.dim // 2
        freqs = torch.exp(-math.log(1000) * torch.arange(half, device=t.device) / half)
        args  = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)],
                     dim=-1)

# Residual Block with Time Conditioning
