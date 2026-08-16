import argparse
import os
import time
import glob
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from models import NAFNet, LayerWiseNAFNet, Restormer, ResUNet


def load_model(model_name, weights_path, device):
    if model_name == 'nafnet':
        model = NAFNet(in_c=1, out_c=1, width=32).to(device)
    elif model_name == 'nafnet_layerwise':
        model = LayerWiseNAFNet(in_c=1, out_c=1, width=32).to(device)
    elif model_name == 'restormer':
        model = Restormer(in_c=1, out_c=1, dim=32).to(device)
    else:
        model = ResUNet(in_c=1, out_c=1, features=32).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def infer_single(model, img_path, device):
    """Load a single image (.npy or .png/.jpg) and run model inference."""
    if img_path.endswith('.npy'):
        arr = np.load(img_path).astype(np.float32)
        # Normalize if needed (raw floats or 0-255 uint8 stored as float)
        if arr.max() > 1.0:
            arr = arr / 255.0
    else:
        arr = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

    inp = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(inp)
    out_np = out.squeeze().cpu().numpy()
    out_np = np.clip(out_np * 255.0, 0, 255).astype(np.uint8)
    return out_np


def run_batch(args):
    """Run inference over an entire folder and save predictions."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🚀 Running batch inference on: {device}")

    model = load_model(args.model, args.weights, device)

    # Find all test files (support .npy, .png, .jpg, .tif)
    extensions = ['*.npy', '*.png', '*.jpg', '*.tif', '*.tiff']
    test_files = []
    for ext in extensions:
        test_files += glob.glob(os.path.join(args.input_dir, '**', ext), recursive=True)
        test_files += glob.glob(os.path.join(args.input_dir, ext))
    test_files = sorted(list(set(test_files)))

    if len(test_files) == 0:
        print(f"❌ No test files found in: {args.input_dir}")
        return

    print(f"📂 Found {len(test_files)} test files.")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'npy'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'png'), exist_ok=True)

    total_time = 0.0
    for path in tqdm(test_files, desc="Inferring"):
        fname = os.path.basename(path)
        stem = Path(fname).stem

        t0 = time.time()
        restored = infer_single(model, path, device)
        t1 = time.time()
        total_time += (t1 - t0)

        # Save as .npy (required for evaluation)
        np.save(os.path.join(args.output_dir, 'npy', f'{stem}.npy'), restored)
        # Save as .png for visual inspection
        cv2.imwrite(os.path.join(args.output_dir, 'png', f'{stem}.png'), restored)

    avg_ms = (total_time / len(test_files)) * 1000
    print(f"\n✅ Inference complete!")
    print(f"   Processed  : {len(test_files)} images")
    print(f"   Avg latency: {avg_ms:.2f} ms/image")
    print(f"   Results saved to: {args.output_dir}/")


def run_single(args):
    """Run inference on a single image and save side-by-side comparison."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.model, args.weights, device)

    if args.input.endswith('.npy'):
        img = np.load(args.input).astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0
        img_uint8 = (img * 255).astype(np.uint8)
    else:
        img_uint8 = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
        img = img_uint8.astype(np.float32) / 255.0

    t0 = time.time()
    inp = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(inp)
    t1 = time.time()

    restored = np.clip(out.squeeze().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    print(f"⚡ Inference Time: {(t1 - t0) * 1000:.2f} ms")

    # Resize input to match output for side-by-side
    if img_uint8.shape != restored.shape:
        img_uint8 = cv2.resize(img_uint8, (restored.shape[1], restored.shape[0]))

    combined = np.concatenate((img_uint8, restored), axis=1)
    cv2.imwrite(args.output, combined)
    print(f"💾 Saved side-by-side comparison to: {args.output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LayerWiseNAFNet Inference — KLA SEMICON Hackathon')
    parser.add_argument('--model', type=str, default='nafnet_layerwise',
                        choices=['nafnet', 'nafnet_layerwise', 'restormer', 'resunet'])
    parser.add_argument('--weights', type=str, default='checkpoints/nafnet_layerwise_final.pth')
    parser.add_argument('--mode', type=str, default='batch', choices=['single', 'batch'])
    # Batch mode
    parser.add_argument('--input_dir', type=str, default='data/test', help='Folder of noisy test images')
    parser.add_argument('--output_dir', type=str, default='predictions', help='Output folder for predictions')
    # Single mode
    parser.add_argument('--input', type=str, default=None, help='Single input image path')
    parser.add_argument('--output', type=str, default='output.png', help='Output comparison image')
    args = parser.parse_args()

    if args.mode == 'batch':
        run_batch(args)
    else:
        run_single(args)
