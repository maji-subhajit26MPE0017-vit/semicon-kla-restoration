# Semiconductor Wafer Image Restoration — SSTP Crusaders (KLA Track)

This is the SSTP Crusaders submission for the KLA track of SEMICON India Hackathon 2026.
The task: given noisy 128×128 semiconductor wafer images, recover clean 256×256 ground truth images.
That means the model has to simultaneously denoise and super-resolve (2×) in a single forward pass.

We built a custom architecture called LayerWiseNAFNet and trained it with a triple-component loss function.
The evaluation engine is designed to handle any input dataset — arbitrary resolution, any image format,
any value range — without needing any manual configuration changes.

---

## Architecture

Base: NAFNet (Nonlinear Activation Free Network). We made three specific modifications:

**1. Layer-wise recalibration**  
Standard NAFNet applies the same processing at every scale. Semiconductor images have scale-dependent
noise — speckle noise dominates at fine scales, Gaussian noise at coarse scales. We added a lightweight
per-scale SE-style gate (AdaptiveAvgPool → GELU bottleneck → Sigmoid) at each encoder depth. This
lets the model independently learn which features to amplify or suppress at each frequency band before
passing them down.

**2. Deeper blocks**  
Increased the encoder stages from a symmetric `[2, 2, 2, 2]` to a much deeper, asymmetric `[2, 2, 4, 8]` configuration. Combined with
width=64 (up from 48), this gives a massive 43M parameter capacity (up from 17M) while still training in under 2 hours
on a T4 GPU.

**3. Integrated 2× super-resolution**  
The output goes through a PixelShuffle(2) block directly inside the network rather than as a
post-processing step. This means the model's gradients during training account for both the
denoising quality and the upsampling quality jointly.

---

## Loss Function

We use a triple-component loss:

```
L = Charbonnier(pred, gt)  +  0.05 × EdgeLoss(pred, gt)  +  0.1 × SSIMLoss(pred, gt)
```

- **Charbonnier**: A smooth L1 variant. Better than MSE for sparse, high-contrast features like semiconductor defects.
- **EdgeLoss**: Sobel gradient loss. Penalises blurry edges — critical because the defects we're trying to preserve ARE the edges.
- **FrequencyLoss**: FFT-based frequency domain loss (safe, NaN-free float32 implementation). Recovers fine textures and high-frequency speckle patterns that pixel losses blur out.

---

## Training Configuration

| Setting | Value | Reason |
|---------|-------|--------|
| Epochs | 50 | Model requires full warm-restarts to converge |
| LR schedule | CosineAnnealingWarmRestarts (T0=10) | Warm restarts escape local minima that flat cosine decay gets stuck in |
| Batch size | 6 | Safely fits T4 16GB VRAM with width=64 |
| Loss weights | α=0.01, β=0.01 | Instructs the model to heavily prioritize pixel MSE (raw PSNR) over perceptual loss |
| Patch size | 128 | Random crops give 30× data diversity vs. whole-image training |
| Gradient clipping | 1.0 | Prevents loss spikes from mixed precision |
| Best checkpoint | by PSNR | Saves the epoch with peak performance, not just the last one |

---

## Results

| Epoch | PSNR (255-scale) |
|-------|------|
| 1 | ~60.02 dB |
| 10 | ~73.88 dB |
| 30 | ~75.29 dB |
| 50 (best) | **75.39 dB** *(Final Checkpoint)* |

---

## Setup

```bash
git clone https://github.com/<YOUR_USERNAME>/semicon-kla-restoration.git
cd semicon-kla-restoration
pip install torch torchvision numpy opencv-python scikit-image tqdm
```

Download weights and place in `checkpoints/`:
> [nafnet_layerwise_best.pth — Google Drive](https://drive.google.com/PLACEHOLDER)

---

## Inference (Evaluation)

```bash
python evaluate.py \
    --input_dir /path/to/Test_NoisyLR \
    --output_dir /path/to/output
```

The script auto-detects everything: image format (.npy, .png, .tif), value range (8-bit, 16-bit, float),
channel count, and output SR scale. For large images (> tile_size), it automatically switches to
sliding-window inference with cosine-blended overlap to avoid seams.

Optional flags:
```bash
--tile_size 256    # increase for higher-res images (default 128)
--overlap   32     # tile overlap in pixels (default 16)
--no_tta           # skip test-time augmentation if speed matters more
```

8× test-time augmentation (4 rotations × 2 flips) is on by default. Each augmented version
is inverted before averaging, so the averaging is in the original image space.

---

## Training from scratch

**Google Colab (recommended):** Open `standalone_train_kla_model.ipynb`. It downloads the dataset
automatically and runs 50 epochs on T4. Training takes ~25 minutes.

**Local:**
```bash
python train.py \
    --data_dir /path/to/dataset \
    --model nafnet_layerwise \
    --epochs 50 \
    --batch_size 6 \
    --width 64
```

The dataset loader auto-detects layout (GT/NoisyLR, clean/degraded, input/target, LR/HR).
Point it at any paired image restoration dataset and it will figure out the rest.

---

## Project structure

```
├── evaluate.py                         ← run this for evaluation
├── train.py                            ← training script
├── dataset.py                          ← universal auto-detecting dataset loader
├── requirements.txt
├── standalone_train_kla_model.ipynb    ← Colab notebook
│
├── models/
│   ├── nafnet.py                       ← base NAFNet
│   ├── nafnet_layerwise.py             ← our model
│   ├── restormer.py
│   └── resunet.py
│
├── utils/
│   ├── losses.py                       ← Charbonnier + Edge + SSIM loss
│   └── metrics.py
│
└── checkpoints/
    └── nafnet_layerwise_best.pth       ← download from Drive link above
```

---

## Notes on the evaluation engine

The `evaluate.py` sliding-window uses a cosine (Hanning) blending window instead of flat averaging.
This matters because with flat averaging, tile boundaries show visible seams on large images.
The cosine window tapers to zero at tile edges and peaks at the center, so the blend is smooth
regardless of image size or tile configuration.

The auto-SR-scale detection works by running a 16×16 dummy forward pass on startup and comparing
input vs. output dimensions. If the model outputs 32×32 for a 16×16 input, it sets sr_scale=2
and tiles/blends accordingly. This means the same evaluate.py works for 1× denoising, 2× SR,
or 4× SR models without any code changes.
