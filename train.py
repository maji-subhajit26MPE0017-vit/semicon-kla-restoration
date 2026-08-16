import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import UniversalRestorationDataset
from models import NAFNet, LayerWiseNAFNet, Restormer, ResUNet
from utils import CombinedLoss, calculate_psnr, calculate_ssim


def get_model(args, device):
    name = args.model
    w    = args.width

    if name == 'nafnet':
        model = NAFNet(in_c=1, out_c=1, width=w,
                       enc_blk_nums=[1,1,1,1], dec_blk_nums=[1,1,1,1])
    elif name == 'nafnet_layerwise':
        model = LayerWiseNAFNet(
            in_c=1, out_c=1, width=w,
            middle_blk_num=2,
            enc_blk_nums=[2, 2, 4, 8],
            dec_blk_nums=[2, 2, 2, 2]
        )
    elif name == 'restormer':
        model = Restormer(in_c=1, out_c=1, dim=w)
    elif name == 'resunet':
        model = ResUNet(in_c=1, out_c=1, features=w)
    else:
        raise ValueError(f"Unknown model: {name}")

    total = sum(p.numel() for p in model.parameters())
    print(f"[Model] {name} | width={w} | params={total/1e6:.2f}M")
    return model.to(device)


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Device: {device}")

    # ── Dataset ───────────────────────────────────────────────────────────
    train_ds = UniversalRestorationDataset(
        args.data_dir, is_train=True,
        patch_size=args.patch_size, augment=True
    )
    loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, num_workers=2,
        pin_memory=(device.type == 'cuda'),
        drop_last=True
    )

    # ── Model, Loss, Optimiser ─────────────────────────────────────────────
    model     = get_model(args, device)
    criterion = CombinedLoss(alpha=0.01, beta=0.01).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Cosine with Warm Restarts — escapes local minima at epoch 10, 30, 70...
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    # AMP scaler — only on CUDA, dramatically speeds up training
    use_amp = (device.type == 'cuda')
    scaler  = torch.amp.GradScaler('cuda') if use_amp else None

    os.makedirs(args.save_dir, exist_ok=True)
    best_psnr = 0.0

    print(f"[Train] Starting {args.epochs} epochs | {len(train_ds)} samples | "
          f"batch={args.batch_size} | patch={args.patch_size} | AMP={use_amp}")

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_psnr = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for degraded, clean in pbar:
            degraded = degraded.to(device, non_blocking=True)
            clean    = clean.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                # Forward pass in float16 for speed
                with torch.amp.autocast('cuda'):
                    out = model(degraded)
                # Loss in float32 for numerical stability
                # (Charbonnier sqrt and FrequencyLoss FFT are sensitive)
                loss = criterion(out.float(), clean.float())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                out  = model(degraded)
                loss = criterion(out, clean)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # Guard against any remaining NaN
            if torch.isnan(loss):
                print("[WARN] NaN loss detected — skipping batch")
                optimizer.zero_grad(set_to_none=True)
                continue

            epoch_loss += loss.item()
            with torch.no_grad():
                epoch_psnr += calculate_psnr(out.float(), clean.float(), data_range=255.0)

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'psnr': f"{epoch_psnr / (pbar.n + 1):.2f}",
                'lr':   f"{optimizer.param_groups[0]['lr']:.2e}"
            })

        scheduler.step()

        avg_loss = epoch_loss / len(loader)
        avg_psnr = epoch_psnr / len(loader)
        print(f"Epoch [{epoch+1}/{args.epochs}] Loss: {avg_loss:.4f}  PSNR: {avg_psnr:.2f} dB")

        # Save best checkpoint by PSNR
        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            torch.save(model.state_dict(),
                       os.path.join(args.save_dir, f"{args.model}_best.pth"))
            print(f"  [✓] New best PSNR: {best_psnr:.2f} dB — checkpoint saved")

        if (epoch + 1) % args.save_freq == 0:
            torch.save(model.state_dict(),
                       os.path.join(args.save_dir, f"{args.model}_epoch_{epoch+1}.pth"))

    torch.save(model.state_dict(),
               os.path.join(args.save_dir, f"{args.model}_final.pth"))
    print(f"[Train] Done. Best PSNR: {best_psnr:.2f} dB")
    print(f"[Train] Weights saved to: {args.save_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='SSTP Crusaders — Universal Image Restoration Trainer'
    )
    parser.add_argument('--data_dir',   type=str,   default='data')
    parser.add_argument('--model',      type=str,   default='nafnet_layerwise',
                        choices=['nafnet', 'nafnet_layerwise', 'restormer', 'resunet'])
    parser.add_argument('--width',      type=int,   default=64)
    parser.add_argument('--patch_size', type=int,   default=128)
    parser.add_argument('--batch_size', type=int,   default=6)
    parser.add_argument('--epochs',     type=int,   default=50)
    parser.add_argument('--lr',         type=float, default=2e-4)
    parser.add_argument('--save_dir',   type=str,   default='checkpoints')
    parser.add_argument('--save_freq',  type=int,   default=10)
    args = parser.parse_args()

    train(args)
