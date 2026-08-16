"""
infer.py — LayerWise NAFNet Inference Script
SSTP Crusaders | SEMICON India Hackathon 2026 | KLA Track

Usage:
  # Run on an entire folder of images:
  python infer.py --input_dir path/to/noisy/images --output_dir path/to/results

  # Run on a single image with side-by-side comparison:
  python infer.py --mode single --input path/to/image.npy --output comparison.png

  Works with any image format: .npy, .png, .jpg, .tif
  Works with any value range:  0-1 float, 0-255 uint8, 0-65535 uint16
"""

import argparse
import os
import time
import glob
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from models import LayerWiseNAFNet


def load_model(weights_path, device, width=64):
    """Load the LayerWise NAFNet model from a checkpoint file."""
    model = LayerWiseNAFNet(
        in_c=1, out_c=1,
        width=width,
        middle_blk_num=2,
        enc_blk_nums=[2, 2, 4, 8],
        dec_blk_nums=[2, 2, 2, 2]
    ).to(device)

    ckpt = torch.load(weights_path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    model.load_state_dict(ckpt)
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    print(f"[Model] Loaded LayerWiseNAFNet | width={width} | {total/1e6:.2f}M params")
    return model


def load_image(img_path):
    """
    Load any image format (.npy, .png, .jpg, .tif) and return
    a float32 numpy array normalised to [0, 1].
    """
    if img_path.endswith('.npy'):
        arr = np.load(img_path).astype(np.float32)
    else:
        arr = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Cannot read image: {img_path}")
        arr = arr.astype(np.float32)

    # Normalise to [0, 1] based on actual data range
    if arr.max() > 255.0:
        arr /= 65535.0      # 16-bit
    elif arr.max() > 1.0:
        arr /= 255.0        # 8-bit

    return arr


def infer_image(model, arr, device):
    """
    Run the model on a single 2D image array (H x W, float32 in [0,1]).
    Returns a uint8 numpy array (0-255).
    """
    # Add batch and channel dims: (1, 1, H, W)
    inp = torch.from_numpy(arr[np.newaxis, np.newaxis, ...]).to(device)
    with torch.no_grad():
        out = model(inp)
    out_np = out.squeeze().cpu().numpy()
    return np.clip(out_np * 255.0, 0, 255).astype(np.uint8)


def run_batch(args, model, device):
    """Run inference over an entire folder and save predictions."""
    extensions = ['*.npy', '*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
    test_files = []
    for ext in extensions:
        test_files += glob.glob(os.path.join(args.input_dir, ext))
        test_files += glob.glob(os.path.join(args.input_dir, '**', ext), recursive=True)
    test_files = sorted(set(test_files))

    if not test_files:
        print(f"[ERROR] No images found in: {args.input_dir}")
        return

    print(f"[INFO] Found {len(test_files)} images to process")
    os.makedirs(args.output_dir, exist_ok=True)

    total_time = 0.0
    for path in tqdm(test_files, desc="Restoring"):
        stem = Path(path).stem
        try:
            arr = load_image(path)
        except Exception as e:
            print(f"[WARN] Skipping {path}: {e}")
            continue

        t0 = time.time()
        restored = infer_image(model, arr, device)
        total_time += time.time() - t0

        # Save .npy (primary evaluation format for hackathon)
        np.save(os.path.join(args.output_dir, f'{stem}.npy'), restored)
        # Save .png for visual inspection
        cv2.imwrite(os.path.join(args.output_dir, f'{stem}.png'), restored)

    avg_ms = (total_time / len(test_files)) * 1000
    print(f"\n[DONE] Inference complete!")
    print(f"       Processed   : {len(test_files)} images")
    print(f"       Avg latency : {avg_ms:.2f} ms/image")
    print(f"       Output dir  : {args.output_dir}/")


def run_single(args, model, device):
    """Run inference on one image and save a side-by-side comparison PNG."""
    arr = load_image(args.input)
    img_uint8 = (arr * 255).astype(np.uint8)

    t0 = time.time()
    restored = infer_image(model, arr, device)
    elapsed = (time.time() - t0) * 1000

    print(f"[INFO] Inference time: {elapsed:.2f} ms")

    # Resize input to match output resolution for side-by-side display
    if img_uint8.shape != restored.shape:
        img_uint8 = cv2.resize(img_uint8, (restored.shape[1], restored.shape[0]))

    combined = np.concatenate((img_uint8, restored), axis=1)
    cv2.imwrite(args.output, combined)
    np.save(args.output.replace('.png', '.npy'), restored)
    print(f"[DONE] Side-by-side saved: {args.output}")
    print(f"       Restored .npy saved: {args.output.replace('.png', '.npy')}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='LayerWiseNAFNet Inference — SEMICON India Hackathon 2026',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--weights',   type=str, default='checkpoints/nafnet_layerwise_best.pth',
                        help='Path to the trained model checkpoint (.pth file)')
    parser.add_argument('--width',     type=int, default=64,
                        help='Model width — must match what you trained with')
    parser.add_argument('--mode',      type=str, default='batch', choices=['single', 'batch'],
                        help='batch: process a folder | single: process one image')
    # Batch mode arguments
    parser.add_argument('--input_dir', type=str, default='dataset/Test_NoisyLR',
                        help='[batch] Folder of noisy test images')
    parser.add_argument('--output_dir',type=str, default='predictions',
                        help='[batch] Folder to save restored predictions')
    # Single image arguments
    parser.add_argument('--input',     type=str, default=None,
                        help='[single] Path to one input image')
    parser.add_argument('--output',    type=str, default='restored_comparison.png',
                        help='[single] Path to save the side-by-side comparison PNG')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")

    if not os.path.isfile(args.weights):
        print(f"[ERROR] Checkpoint not found: {args.weights}")
        print("        Download it from the Google Drive link in README.md")
        exit(1)

    model = load_model(args.weights, device, width=args.width)

    if args.mode == 'batch':
        run_batch(args, model, device)
    else:
        if not args.input:
            print("[ERROR] --input is required in single mode")
            exit(1)
        run_single(args, model, device)
