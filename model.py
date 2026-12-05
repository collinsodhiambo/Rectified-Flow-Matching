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

class SelfAttention2d(nn.Module):
    def __init__(self,
                 channels: int,
                 num_heads: int = 4
                 ):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        h          = self.norm(x).view(B, C, H * W).transpose(1, 2) # [B. HW, C]
        h, _       = self.attn(h, h, h, need_weights=False)
        h          = h.transpose(1, 2).view(B, C, H, W)
        return x + h

# Residual Block with Time Conditioning
class ResBlock(nn.Module):
    def __init__(self, 
                 in_c : int,
                 out_c: int,
                 cond_dim: int,
                 use_attn: bool = False
                 ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)

        self.cond_mlp = nn.Linear(cond_dim, out_c * 2)

        self.norm1 = nn.GroupNorm(8, in_c)
        self.norm2 = nn.GroupNorm(8, out_c)

        self.attn  = SelfAttention2d(out_c) if use_attn else nn.Identity()

        self.shortcut = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self,
                x: torch.Tensor,
                cond_emb: torch.Tensor
                ):
        h = self.conv1(F.silu(self.norm1(x)))

        # FiLM conditioning: modulates both scale and shift
        scale, shift = self.cond_mlp(F.silu(cond_emb))[:, :, None, None].chunk(2, dim=1)
        h            = self.norm2(h) * (1 + scale) + shift
        h            = self.conv2(F.silu(h))
        return self.attn(h + self.shortcut(x))

# U-Net Velocity Predictor
class FlowUNet(nn.Module):
    def __init__(self,
                 base_c: int = 64,
                 time_dim: int= 128
                 ) -> None:
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        # Encoder
        self.in_conv = nn.Conv2d(3, base_c, 3, padding=1)
        self.down1 = ResBlock(base_c, base_c * 2, time_dim) # 32x32 -> 16x16
        self.down2 = ResBlock(base_c * 2, base_c * 4, time_dim) # 16x16 -> 8x8
        self.pool = nn.AvgPool2d(2)

        # Bottleneck
        self.mid = ResBlock(base_c * 4, base_c * 4, time_dim)

        # Decoder
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.up1 = ResBlock(base_c * 8, base_c * 2, time_dim)
        self.up2 = ResBlock(base_c * 4, base_c, time_dim)
        self.out_conv = nn.Conv2d(base_c, 3, 3, padding=1)

    def forward(self,
                x: torch.Tensor,
                t: torch.Tensor
                ):
        t_emb = self.time_mlp(t)
        h0    = self.in_conv(x)

        h1    = self.down1(self.pool(h0), t_emb)
        h2    = self.down2(self.pool(h1), t_emb)

        h     = self.mid(h2, t_emb)

        h     = self.up1(torch.cat([h, h2],
                                   dim=1),
                         t_emb)
        h     = self.up(h)
        h     = self.up2(torch.cat([h, h1],
                                   dim=1),
                         t_emb)
        h     = self.up(h)
        return self.out_conv(h + h0)

if __name__ == "__main__":
    model = FlowUNet(base_c=64, time_dim=128)
    print(f"Num Parameters: {sum([p.numel() for p in model.parameters()])}")

    x = torch.randn(4, 3, 32, 32)
    t = torch.randn(4)

    y = model(x, t)
    print(y.shape)
