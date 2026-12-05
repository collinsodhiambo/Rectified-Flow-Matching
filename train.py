import os
import torch
import argparse
from torch import nn
from tqdm import tqdm
from torch.optim import AdamW
from torchvision.utils import save_image
from model import EMA, FlowUNet
from torchvision.transforms import v2
from torchvision import datasets
from torch.utils.data import DataLoader
from torch.nn import functional as F


ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--decay", type=float, default=0.999)
ap.add_argument("--cond-dim", type=int, default=256)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--cfg-scale", type=float, default=3.0)
ap.add_argument("--p-uncond", type=float, default=0.1)
ap.add_argument("--base-channels", type=int, default=128)
ap.add_argument("--dataset", type=str, choices="celeba flowers imagenet food cars city".split(), default='flowers')
args = ap.parse_args()

torch.manual_seed(42)
torch.cuda.manual_seed(42)
BATCH_SIZE = args.batch_size
LR         = args.lr
EPOCHS     = args.epochs
MAX_NORM   = 1.0
device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform  = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Scale to [-1, 1]
])

dataset    = datasets.CIFAR10(root   = "./data",
                           train     = True,
                           download  = True,
                           transform = transform)
loader     = DataLoader(dataset,
                    batch_size  = BATCH_SIZE,
                    shuffle     = True,
                    num_workers = os.cpu_count() or 2,
                    drop_last   = True)

@torch.no_grad()
def sample_cifar(num_images: int = 64,
                 steps     : int = 50,
                 epoch_step: int = 0
                 ) -> None:
    # Sampling via Euler Intergration

    model.eval()
    x = torch.randn(num_images, 3, 32, 32, device=device)
    dt = 1.0 / steps

    for i in range(steps):
        t = torch.full((num_images,), i * dt, device=device)
        out = model(x, t)
        x = x + out * dt

    # Rescale [-1, 1] to [0, 1]
    x = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
    save_image(x, f"cifar10_flow_step_{epoch_step}.png", nrow = 8)

model      = FlowUNet(base_c=64).to(device)
optimizer  = AdamW(params=model.parameters(),
                  lr=LR)

for epoch in range(1, 1 + EPOCHS):
    pbar = tqdm(
        loader,
        desc=f"Training Epoch {epoch:02d}/{EPOCHS}",
        unit="batch"
    )
    total_loss = 0.0
    BEST_LOSS  = float("inf")
    for x1, _ in pbar:
        x1 = x1.to(device)
        x0 = torch.randn_like(x1)
        t  = torch.rand(x1.size(0), device=device)

        # Broadcast t to [B, 1, 1, 1] for image tensors
        t_view   = t[:, None, None, None]
        xt       = (1 - t_view) * x0 + t_view * x1
        target_v = x1 - x0

        pred_v   = model(xt, t)
        loss     = F.mse_loss(pred_v, target_v)

        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=MAX_NORM)
        optimizer.step()

        loss = loss.detach().cpu().item()
        norm = norm.detach().cpu().item()
        total_loss += 1.0 / len(loader) * loss

        tqdm.write(f"Loss: {loss:.4f}\t|\tNorm: {norm:.4f}")

    tqdm.write(f"Epoch {epoch}/{EPOCHS}: Loss: {total_loss:.4f}")
    sample_cifar(epoch_step=epoch)
    if total_loss < BEST_LOSS:
        torch.save(model.state_dict(), "model_weights.pt")

