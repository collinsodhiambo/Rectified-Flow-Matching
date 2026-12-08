
import torch
from tqdm import tqdm
from model import FlowUNet
from torchvision.utils import save_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load("ema_model_weights.pt", weights_only=True, map_location=device)
net = FlowUNet(base_c=128, num_classes=102, cond_dim=256).to(device)
net.load_state_dict(ckpt)
net.eval()

@torch.no_grad()
def visualize_trajectory_peek(
    num_images: int = 8,
    steps: int = 25,
    cfg_scale: float = 3.0,
) -> None:
    torch.manual_seed(42)
    x = torch.randn(num_images, 3, 64, 64, device=device)
    # 8 distinct random flower classes (1 per row)
    yc = torch.randint(low=0, high=102, size=(num_images,), device=device)
    yuc = torch.full_like(yc, fill_value=net.null_class)
    dt = 1.0 / steps

    # Steps at which we want to inspect x_t and the one-shot x1_pred
    capture_steps = {0, 5, 10, 15, 20, steps - 1}
    xt_snapshots = []
    x1_pred_snapshots = []

    def get_v(x_curr, t_val):
        t_b = torch.full((num_images,), t_val, device=device)
        v_c, v_u = net(
            torch.cat([x_curr, x_curr]),
            torch.cat([t_b, t_b]),
            torch.cat([yc, yuc]),
        ).chunk(2, dim=0)
        return v_u + cfg_scale * (v_c - v_u)

    def to_rgb(tensor):
        return (tensor.clamp(-1.0, 1.0) + 1.0) * 0.5

    for i in tqdm(range(steps)):
        t_curr, t_next = i * dt, (i + 1) * dt
        v1 = get_v(x, t_curr)

        if i in capture_steps:
            # One-shot jump from current x_t all the way to t = 1.0
            x1_pred = x + (1.0 - t_curr) * v1
            xt_snapshots.append(to_rgb(x).cpu())
            x1_pred_snapshots.append(to_rgb(x1_pred).cpu())

        if i == steps - 1:
            x = x + v1 * dt
        else:
            v2 = get_v(x + v1 * dt, t_next)
            x = x + 0.5 * (v1 + v2) * dt

    # Append final t = 1.0 output
    xt_snapshots.append(to_rgb(x).cpu())
    x1_pred_snapshots.append(to_rgb(x).cpu())

    # Arrange grid: for each image, show its evolution left-to-right across time
    # Top 8 rows = actual noisy trajectory x_t
    # Bottom 8 rows = model's one-shot final guess x1_pred at each step
    num_cols = len(xt_snapshots)
    xt_grid = torch.stack(xt_snapshots, dim=1).reshape(-1, 3, 64, 64)
    x1_grid = torch.stack(x1_pred_snapshots, dim=1).reshape(-1, 3, 64, 64)

    combined = torch.cat([xt_grid, x1_grid], dim=0)
    save_image(combined, "trajectory_peek.png", nrow=num_cols)
    print(f"Saved trajectory_peek.png ({num_cols} time columns: t=0.0 -> t=1.0)")

visualize_trajectory_peek(num_images=8, steps=25, cfg_scale=3.0)
