import argparse
import os
import sys
import glob
import time
import numpy as np
import torch
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Final Submission Engine — SSTP Crusaders
# SEMICON India Hackathon 2026 | KLA Track
# ─────────────────────────────────────────────────────────────────────────────


def _load_raw(path):
    """Load .npy format and return float32 in [0,1]."""
    arr = np.load(path).astype(np.float32)
    if arr.max() > 255.0:
        arr /= 65535.0
    elif arr.max() > 1.0:
        arr /= 255.0
    return arr


def _to_tensor(arr, device):
    """HxW or HxWxC → 1xCxHxW tensor on device."""
    if arr.ndim == 2:
        t = torch.from_numpy(arr[np.newaxis, np.newaxis, ...])      # 1x1xHxW
    else:
        t = torch.from_numpy(arr.transpose(2, 0, 1)[np.newaxis, ...])  # 1xCxHxW
    return t.to(device)


def _tta_forward(model, tensor):
    """
    8x TTA: 4 rotations × 2 flips.
    Applies each transform, runs the model, reverses the transform, averages.
    """
    results = []
    for k in range(4):
        for flip in [False, True]:
            t = torch.rot90(tensor, k, [2, 3])
            if flip:
                t = torch.flip(t, [3])
            with torch.no_grad():
                out = model(t)
            if flip:
                out = torch.flip(out, [3])
            out = torch.rot90(out, -k, [2, 3])
            results.append(out)
    return torch.stack(results).mean(dim=0)


def _infer_tile(model, arr, device, use_tta, tile_size, overlap):
    """
    Sliding-window inference for arbitrary resolution inputs.
    Tiles are blended with a linear overlap weighting to prevent seams.
    """
    h, w = arr.shape[:2]
    tensor = _to_tensor(arr, device)

    # Probe output size from a tiny forward pass to detect SR scale
    with torch.no_grad():
        probe = model(torch.zeros(1, tensor.shape[1], 16, 16, device=device))
    sr_scale = probe.shape[2] // 16

    out_h, out_w = h * sr_scale, w * sr_scale
    n_ch = probe.shape[1]

    out_arr    = np.zeros((n_ch, out_h, out_w), dtype=np.float64)
    weight_map = np.zeros((n_ch, out_h, out_w), dtype=np.float64)

    stride    = tile_size - overlap
    out_tile  = tile_size * sr_scale
    out_over  = overlap * sr_scale

    # Cosine blending window — smooth weight that tapers at edges
    win1d  = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    win2d  = np.outer(win1d, win1d)                                # (tile, tile)
    win_sr = np.kron(win2d, np.ones((sr_scale, sr_scale)))         # (out_tile, out_tile)

    for y in range(0, max(h - overlap, 1), stride):
        y = min(y, h - tile_size)
        for x in range(0, max(w - overlap, 1), stride):
            x = min(x, w - tile_size)
            tile = arr[y:y+tile_size, x:x+tile_size]
            t    = _to_tensor(tile, device)

            if use_tta:
                out = _tta_forward(model, t)
            else:
                with torch.no_grad():
                    out = model(t)

            out_np = out.squeeze(0).cpu().numpy()                  # CxH'xW'
            oy, ox = y * sr_scale, x * sr_scale

            out_arr[:, oy:oy+out_tile, ox:ox+out_tile]    += out_np * win_sr
            weight_map[:, oy:oy+out_tile, ox:ox+out_tile] += win_sr

    weight_map = np.where(weight_map == 0, 1, weight_map)
    result = (out_arr / weight_map).squeeze()
    
    # Requirement: Output values are within [0,1] and contain no NaN or Inf values.
    # Requirement: Outputs are grayscale arrays with shape (H, W) or (H, W, 1).
    result = np.clip(result, 0.0, 1.0).astype(np.float32)
    
    # Ensure there are no NaNs or Infs
    result = np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=0.0)
    
    return result


def load_model(weights, device):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, script_dir)
    from models import LayerWiseNAFNet

    model = LayerWiseNAFNet(
        in_c=1, out_c=1, width=64,
        middle_blk_num=2,
        enc_blk_nums=[2, 2, 4, 8],
        dec_blk_nums=[2, 2, 2, 2]
    )
    ckpt = torch.load(weights, map_location=device)
    # Handle both raw state_dict and wrapped checkpoints
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    model.load_state_dict(ckpt)
    model.eval().to(device)
    return model


def main():
    parser = argparse.ArgumentParser(
        description='SSTP Crusaders — Final Submission KLA Track'
    )
    # Positional arguments as required: python run.py <input-dir> <output-dir>
    parser.add_argument('input_dir', help='Folder of noisy/degraded input images (.npy)')
    parser.add_argument('output_dir', help='Folder to write restored images (.npy)')
    
    # Optional arguments, but with defaults so it runs without user interaction
    parser.add_argument('--weights', default=os.path.join(
                            os.path.dirname(os.path.abspath(__file__)),
                            'checkpoints', 'nafnet_layerwise_best.pth'),
                        help='Path to .pth weights file')
    parser.add_argument('--tile_size', type=int, default=128, help='Tile size for large-image inference')
    parser.add_argument('--overlap', type=int, default=16, help='Tile overlap (pixels)')
    parser.add_argument('--no_tta', action='store_true', help='Disable TTA (faster but lower PSNR)')
    
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        sys.exit(f"[ERROR] input_dir not found: {args.input_dir}")
    if not os.path.isfile(args.weights):
        sys.exit(f"[ERROR] weights not found: {args.weights}\n"
                 f"        Make sure checkpoints/nafnet_layerwise_best.pth exists.")

    # Requirement: It creates the output directory if it does not already exist.
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print(f"  SSTP Crusaders — Final Evaluation Run")
    print(f"{'='*60}")
    print(f"  Input   : {args.input_dir}")
    print(f"  Output  : {args.output_dir}")
    print(f"  Device  : {device}")
    print(f"{'='*60}\n")

    model = load_model(args.weights, device)

    # Requirement: run.py reads all .npy files from the input directory.
    # It says "from the input directory", we will check recursively just in case, but prioritize flat.
    files = sorted(glob.glob(os.path.join(args.input_dir, '*.npy')))
    if not files:
        # Fallback to recursive if empty
        files = sorted(glob.glob(os.path.join(args.input_dir, '**', '*.npy'), recursive=True))
        
    if not files:
        print(f"[WARNING] No .npy files found in: {args.input_dir}")
        sys.exit(0)

    print(f"[INFO] {len(files)} .npy files to process\n")

    total_t = 0.0
    for i, fpath in enumerate(files):
        # Requirement: Each output has the same filename as its corresponding input.
        # We use os.path.basename to ensure it's saved flat in the output_dir
        filename = os.path.basename(fpath)
        
        try:
            arr = _load_raw(fpath)
        except Exception as e:
            print(f"[WARN] Skipping {fpath}: {e}")
            continue

        t0 = time.time()
        
        # Requirement: Outputs are grayscale arrays with shape (H, W) or (H, W, 1).
        # Requirement: Output values are within [0,1] and contain no NaN or Inf values.
        restored = _infer_tile(
            model, arr, device,
            use_tta=not args.no_tta,
            tile_size=args.tile_size,
            overlap=args.overlap
        )
        total_t += time.time() - t0

        # Requirement: Generates one restored .npy file for every input file.
        out_path = os.path.join(args.output_dir, filename)
        np.save(out_path, restored)

        if (i + 1) % 50 == 0 or (i + 1) == len(files):
            print(f"[INFO] {i+1}/{len(files)} done | "
                  f"avg {total_t/(i+1)*1000:.1f} ms/img")

    print(f"\n{'='*60}")
    print(f"  DONE — {len(files)} images restored")
    print(f"  Avg latency : {total_t/len(files)*1000:.1f} ms/image")
    print(f"  Output dir  : {args.output_dir}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
