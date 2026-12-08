import torch
from tqdm import tqdm
from model import FlowUNet
from torchvision.utils import save_image

ckpt = torch.load("ema_model_weights.pt",
                  weights_only=True,
                  map_location='cpu')
net = FlowUNet(base_c=128,
               num_classes=102,
               cond_dim=256)
net.load_state_dict(ckpt)
net.eval()

@torch.no_grad()
def sample_images(num_images: int = 64,
                 steps     : int = 25,
                 epoch_step: int = 0,
                 cfg_scale: float = 3.0,
                  device='cpu'
                 ) -> None:
    # Heun's 2nd-Order Sampler with CFG + EMA

    x   = torch.randn(num_images, 3, 64, 64, device=device)
    yc  = torch.randint(low=0, high=101, size=(8,1)).repeat(1, 8).view(-1)
    yuc = torch.full_like(yc, fill_value=net.null_class)
    dt = 1.0 / steps

    def get_v(x_curr, t_val):
        t_b = torch.full((num_images,), t_val, device=device)
        v_c, v_u = net(torch.cat([x_curr, x_curr]),
                       torch.cat([t_b, t_b]),
                       torch.cat([yc, yuc])).chunk(2, dim=0)
        return v_u + cfg_scale * (v_c - v_u)

    for i in tqdm(range(steps)):
        t_curr, t_next = i * dt, (i + 1) * dt
        v1 = get_v(x, t_curr)
        if i == steps - 1:
            x = x + v1 * dt
        else:
            v2 = get_v(x + v1 * dt, t_next)
            x  = x + 0.5 * (v1 + v2) * dt

    # Rescale [-1, 1] to [0, 1]
    x = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
    save_image(x, f"test.png", nrow = 8)

sample_images()
