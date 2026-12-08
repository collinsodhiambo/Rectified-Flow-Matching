import os
import torch
import argparse
from torch import nn
from tqdm import tqdm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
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
ap.add_argument("--dataset", type=str, choices="celeba flowers food cars".split(), default='flowers')
args = ap.parse_args()

torch.manual_seed(42)
torch.cuda.manual_seed(42)
BATCH_SIZE = args.batch_size
LR         = args.lr
EPOCHS     = args.epochs
MAX_NORM   = 1.0
device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform  = v2.Compose([
    v2.ToImage(),
    v2.Resize((64, 64), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Scale to [-1, 1]
])

if args.dataset == "flowers":
    ds_class = datasets.Flowers102
    splits = "train test val".split()

elif args.datasets == "celeba":
    ds_class = datasets.CelebA
    splits   = ["all"]

elif args.datasets == "food":
    ds_class = datasets.Food101
    splits   = "train test".split()

else:
    ds_class = datasets.StanfordCars
    splits   = "train test".split()

dsets = []
for split in splits:
    ds = ds_class(root="./data", split=split, download=True, transform=transform)
    dsets.append(ds)

dataset = torch.utils.data.ConcatDataset(dsets)
loader     = DataLoader(dataset,
                    batch_size  = BATCH_SIZE,
                    shuffle     = True,
                    pin_memory=torch.cuda.is_available(),
                    num_workers = os.cpu_count() or 2,
                    drop_last   = True)

@torch.no_grad()
def sample_images(num_images: int = 64,
                 steps     : int = 25,
                 epoch_step: int = 0,
                 class_id: int = 0,
                 cfg_scale: float = 3.0
                 ) -> None:
    # Heun's 2nd-Order Sampler with CFG + EMA

    net = ema.ema_model
    x   = torch.randn(num_images, 3, 64, 64, device=device)
    yc  = torch.full((num_images,), class_id, dtype=torch.long, device=device)
    yuc = torch.full_like(yc, fill_value=net.null_class)
    dt = 1.0 / steps

    def get_v(x_curr, t_val):
        t_b = torch.full((num_images,), t_val, device=device)
        v_c, v_u = net(torch.cat([x_curr, x_curr]),
                       torch.cat([t_b, t_b]),
                       torch.cat([yc, yuc])).chunk(2, dim=0)
        return v_u + cfg_scale * (v_c - v_u)

    for i in range(steps):
        t_curr, t_next = i * dt, (i + 1) * dt
        v1 = get_v(x, t_curr)
        if i == steps - 1:
            x = x + v1 * dt
        else:
            v2 = get_v(x + v1 * dt, t_next)
            x  = x + 0.5 * (v1 + v2) * dt

    # Rescale [-1, 1] to [0, 1]
    x = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
    save_image(x, f"flowers64_flow_epoch_{epoch_step}_class_{class_id}.png", nrow = 8)

model      = FlowUNet(base_c=args.base_channels,
                      num_classes=102, #len(ds.num_classes),
                      cond_dim=args.cond_dim).to(device)
optimizer  = AdamW(params=model.parameters(),
                  lr=LR)
scheduler  = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
ema        = EMA(model, decay=args.decay)
#scaler     = torch.amp.GradScaler('cuda') # Mixed Precision training

def train():
    BEST_LOSS  = float("inf")
    for epoch in range(1, 1 + EPOCHS):
        pbar = tqdm(
            loader,
            desc=f"Training Epoch {epoch:02d}/{EPOCHS}",
            unit="batch"
        )
        total_loss = 0.0
        for x1, y in pbar:
            x1 = x1.to(device, non_blocking=True)
            y  = y.to(device, non_blocking=True)
            x0 = torch.randn_like(x1)
            t  = torch.sigmoid(torch.randn(x1.size(0), device=device)) # Logit-normal sampling

            drop_mask = torch.rand(y.size(0), device=device) < args.p_uncond
            y_input   = torch.where(drop_mask, model.null_class, y)

            t_view    = t.view(-1, 1, 1, 1)
            xt        = (1 - t_view) * x0 + t_view * x1

            target_v = x1 - x0

            #with torch.amp.autocast("cuda", dtype=torch.float16):
            pred_v   = model(xt, t, y_input)
            loss     = F.mse_loss(pred_v, target_v)

            optimizer.zero_grad()
            #scaler.scale(loss).backward()
            loss.backward()
            #scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=MAX_NORM)
            optimizer.step()
            #scaler.step(optimizer)
            #scaler.update()
            ema.update(model)

            loss = loss.detach().cpu().item()
            norm = norm.detach().cpu().item()
            total_loss += 1.0 / len(loader) * loss

            tqdm.write(f"Loss: {loss:.4f}\t|\tNorm: {norm:.4f}")

        tqdm.write(f"Epoch {epoch}/{EPOCHS}: Loss: {total_loss:.4f}")
        sample_images(class_id=0, num_images=64, cfg_scale=args.cfg_scale, epoch_step=epoch, steps=25)
        if total_loss < BEST_LOSS:
            torch.save(model.state_dict(), "model_weights.pt")
            torch.save(ema.ema_model.state_dict(), "ema_model_weights.pt")

        scheduler.step()

if __name__ == "__main__":
    train()

