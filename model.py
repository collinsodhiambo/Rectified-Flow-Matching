import copy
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

        nn.init.zeros_(self.cond_mlp.weight)
        nn.init.zeros_(self.cond_mlp.bias)

        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.weight)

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
                 base_c: int = 128,
                 cond_dim: int= 256,
                 num_classes: int = 102,
                 ) -> None:
        super().__init__()

        self.null_class = num_classes

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim)
        )

        self.class_emb = nn.Embedding(num_classes + 1, cond_dim)

        # Encoder: 64x64 -> 32x32 -> 16x16 -> 8x8
        self.in_conv = nn.Conv2d(3, base_c, 3, padding=1)
        self.down1 = ResBlock(base_c, base_c * 2, cond_dim, use_attn=False) # 32x32
        self.down2 = ResBlock(base_c * 2, base_c * 4, cond_dim, use_attn=True) # 16x16
        self.down3 = ResBlock(base_c * 4, base_c * 4, cond_dim, use_attn=True)
        self.pool = nn.AvgPool2d(2)

        # Bottleneck (8x8 with self-attention)
        self.mid1 = ResBlock(base_c * 4, base_c * 4, cond_dim, use_attn=True)
        self.mid2 = ResBlock(base_c * 4, base_c * 4, cond_dim, use_attn=False)

        # Decoder: 8x8 -> 16x16 -> 32x32 -> 64x64
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.up1 = ResBlock(base_c * 8, base_c * 4, cond_dim, use_attn=True)
        self.up2 = ResBlock(base_c * 8, base_c * 2, cond_dim, use_attn=True)
        self.up3 = ResBlock(base_c * 4, base_c, cond_dim, use_attn=False)
        self.out_conv = nn.Conv2d(base_c, 3, 3, padding=1)
        self.out_norm = nn.GroupNorm(8, base_c)

    def forward(self,
                x: torch.Tensor,
                t: torch.Tensor,
                y: torch.Tensor
                ):
        c  = self.time_mlp(t) + self.class_emb(y)
        h0 = self.in_conv(x)

        h1 = self.down1(self.pool(h0), c)
        h2 = self.down2(self.pool(h1), c)
        h3 = self.down3(self.pool(h2), c)

        h  = self.mid2(self.mid1(h3, c), c)

        h  = self.up(self.up1(torch.cat([h, h3],
                                        dim=1), c)) # -> 16x16
        h  = self.up(self.up2(torch.cat([h, h2],
                                        dim=1), c)) # -> 32x32
        h  = self.up(self.up3(torch.cat([h, h1],
                                        dim=1), c)) # -> 64x64

        return self.out_conv(F.silu(self.out_norm(h + h0)))

class EMA:
    def __init__(self,
                 model: nn.Module,
                 decay: float = 0.999
                 ):
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.decay = decay
        self.step  = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.step += 1

        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.mul_(d).add_(p, alpha=1.0 - d)


if __name__ == "__main__":
    model = FlowUNet(base_c=128, cond_dim=256)
    print(f"Num Parameters: {sum([p.numel() for p in model.parameters()])}")

    x = torch.randn(4, 3, 64, 64)
    t = torch.randn(4)
    y = torch.randint_like(t, high=102).int()

    y = model(x, t, y)
    print(y.shape)
