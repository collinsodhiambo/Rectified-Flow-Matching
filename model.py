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
class ResBlock(nn.Module):
    def __init__(self, 
                 in_c : int,
                 out_c: int,
                 time_dim: int
                 ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)

        self.time_mlp = nn.Linear(time_dim, out_c)

        self.norm1 = nn.GroupNorm(8, in_c)
        self.norm2 = nn.GroupNorm(8, out_c)

        self.shortcut = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self,
                x: torch.Tensor,
                t_emb: torch.Tensor
                ):
        h = self.conv1(F.silu(self.norm1(x)))

        # Inject time embedding as a channel-wise bias
        h += self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))

        return h + self.shortcut(x)


