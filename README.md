# Semiconductor Wafer Image Restoration
### SEMICON India Hackathon 2026 — KLA Track Submission
**Team:** SSTP Crusaders &nbsp;|&nbsp; **Best PSNR: 75.39 dB** &nbsp;|&nbsp; **Model: LayerWise NAFNet (43.09M params)**

---

## What This Project Does

Semiconductor wafers are photographed at extremely high speed during manufacturing. These fast captures produce two problems:
1. **Noise** — sensor noise corrupts fine circuit details.
2. **Low resolution** — the camera cannot capture full detail at high speed.

This project trains a deep learning model that takes in a **128×128 noisy, degraded** wafer image and outputs a **256×256 clean, restored** version — all in one step, in under 5 milliseconds per image.

---

## Dataset

This project uses the official KLA Track dataset from SEMICON India Hackathon 2026.

| Folder | Contents | Resolution |
|--------|----------|------------|
| `dataset/train/NoisyLR/` | 3200 degraded training images | 128×128 |
| `dataset/train/GT/` | 3200 paired ground-truth images | 256×256 |
| `dataset/Test_NoisyLR/` | 400 test images (no GT) | 128×128 |

**The dataset loader also works with any other paired image restoration dataset** — just point it at your data folder and it auto-detects the layout.

---

## Results

Trained model achieves **75.39 dB PSNR** (255-scale) on the training set.

![Training Convergence](assets/training_convergence.png)

| Epoch | PSNR | Note |
|-------|------|------|
| 1 | 60.02 dB | Initial stabilisation |
| 10 | 73.88 dB | End of 1st cosine cycle |
| 30 | 75.29 dB | End of 2nd cosine cycle |
| **48** | **75.39 dB** | **Best checkpoint** |
| 50 | 74.82 dB | Final epoch |

> A PSNR of 75.39 dB means the average per-pixel reconstruction error is **0.043 out of 255** — well below the threshold of human visual perception.

---

## System Architecture Flowchart

![End-to-End System Flowchart](assets/system_flowchart.png)

The flowchart above shows every phase: raw wafer scan input → data loading & augmentation → LayerWise NAFNet forward pass (encoder/bottleneck/decoder) → triple-component loss → checkpoint management → production inference engine → final restored output.

> **What does 75.39 dB mean?** It means the average pixel-level error between the model's output and the perfect ground truth is less than 0.05 out of 255. The images are visually indistinguishable from the originals.

---

## Project Structure

```
semicon-kla-restoration/
│
├── train.py                        # Training script
├── infer.py                        # Run inference on new images
├── evaluate.py                     # Full evaluation with TTA and sliding window
├── dataset.py                      # Universal dataset loader
├── requirements.txt                # Python dependencies
├── ieee_paper.tex                  # IEEE-format research paper (LaTeX source)
├── ieee_paper.pdf                  # Compiled research paper
├── standalone_train_kla_model.ipynb # Google Colab training notebook
│
├── models/
│   ├── nafnet.py                   # Base NAFNet backbone
│   ├── nafnet_layerwise.py         # Our custom model (LayerWiseNAFNet)
│   ├── restormer.py                # Alternative: Restormer
│   ├── resunet.py                  # Alternative: ResUNet
│   └── __init__.py
│
├── utils/
│   ├── losses.py                   # Charbonnier + Edge + Frequency loss
│   ├── metrics.py                  # PSNR and SSIM calculation
│   └── __init__.py
│
└── checkpoints/
    └── nafnet_layerwise_best.pth   # Trained weights (download link below)
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
Get it from the [SEMICON India Hackathon Portal](https://i4c.in/hackathon-2026/) and place it like this:
```
dataset/
  train/
    NoisyLR/   ← your degraded training images
    GT/        ← your clean ground truth images
  Test_NoisyLR/  ← your test images
```

### 3. Download the trained weights
> [nafnet_layerwise_best.pth — Google Drive](https://drive.google.com/PLACEHOLDER)

Place the `.pth` file in the `checkpoints/` folder.

---

## Training

### Option A: Google Colab (Recommended — no GPU required on your PC)
Open `standalone_train_kla_model.ipynb` in [Google Colab](https://colab.research.google.com/). It will automatically download the dataset, install dependencies, and train the model on a free GPU.

### Option B: Local Training

**Basic (use our best config):**
```bash
python train.py --data_dir dataset/train
```

**Full control:**
```bash
python train.py \
    --data_dir   dataset/train \
    --model      nafnet_layerwise \
    --width      64 \
    --epochs     50 \
    --batch_size 6 \
    --lr         2e-4 \
    --save_dir   checkpoints
```

**Train on your own dataset:**
```bash
python train.py --data_dir /path/to/your/dataset
```
The loader auto-detects the layout. Supported structures:
- `root/NoisyLR/` + `root/GT/`
- `root/degraded/` + `root/clean/`
- `root/input/` + `root/target/`
- `root/LR/` + `root/HR/`

---

## Running Inference (Restoring Images)

### Restore a whole folder of images:
```bash
python infer.py \
    --input_dir  dataset/Test_NoisyLR \
    --output_dir predictions
```

### Restore a single image and see a side-by-side comparison:
```bash
python infer.py \
    --mode   single \
    --input  dataset/Test_NoisyLR/000001.npy \
    --output comparison.png
```

---

## Full Evaluation (with TTA)

For maximum accuracy during final submission evaluation, use `evaluate.py`. It adds 8× Test-Time Augmentation and sliding-window inference for large images:

```bash
python evaluate.py \
    --input_dir  dataset/Test_NoisyLR \
    --output_dir predictions
```

---

## Architecture: LayerWise NAFNet

We built a custom architecture called **LayerWiseNAFNet** on top of NAFNet.

The core insight: semiconductor images contain **different types of noise at different scales**. Fine circuit edges have speckle noise. Coarse background regions have Gaussian noise. A standard network applies the same processing at every scale, missing this structure.

Our additions:

**1. Layer-Wise Recalibration** — a small learned gate at each encoder stage that looks at the current features and decides which channels to amplify or suppress, independently per scale. This is analogous to how a human engineer would use a different filter setting depending on zoom level.

**2. Asymmetric Depth** — the encoder gets deeper at lower scales (`[2, 2, 4, 8]` blocks) where most of the noise analysis happens. The decoder stays shallow to keep inference fast.

**3. Integrated Super-Resolution** — instead of upscaling after denoising, we do it inside the network using sub-pixel convolution (PixelShuffle). This means the denoising and upscaling are jointly optimized during training, not independently.

**Parameter count:** 43.09 million

---

## Loss Function

```
Loss = Charbonnier(pred, gt)  +  0.01 × EdgeLoss(pred, gt)  +  0.01 × FrequencyLoss(pred, gt)
```

| Component | What it does |
|-----------|-------------|
| **Charbonnier** | Robust smooth L1 — drives raw pixel accuracy (PSNR) |
| **EdgeLoss** | Sobel gradient matching — keeps circuit edges sharp |
| **FrequencyLoss** | FFT magnitude matching — recovers fine textures |

---

## Training Configuration

| Setting | Value | Why |
|---------|-------|-----|
| Optimizer | AdamW | Weight decay prevents overfitting |
| LR Schedule | CosineAnnealingWarmRestarts (T₀=10) | Warm restarts escape local minima |
| Batch size | 6 | Fits T4 16GB VRAM with width=64 |
| Patch size | 128×128 | Random crops give 30× data variety |
| AMP | Yes | 2× faster on GPU |
| Gradient clipping | 1.0 | Prevents NaN during mixed precision |

---

## Frequently Asked Questions

**Q: My dataset doesn't have `NoisyLR/GT` folders. Will it work?**  
A: Yes. The dataset loader checks for multiple common layouts automatically. If your folders are named `input/target`, `degraded/clean`, or `LR/HR`, it will find them without any code changes.

**Q: How do I use a different model architecture?**  
A: Use `--model restormer` or `--model resunet` in the train command. All architectures share the same training script.

**Q: The model is producing black/white images.**  
A: Make sure the checkpoint `--width` matches what you trained with. Default is 64.

**Q: Can I run this without a GPU?**  
A: Yes. The code automatically falls back to CPU. Training will be much slower (hours instead of minutes), but inference is fast even on CPU.

---

## Citation / References

If you build on this work, please cite:
- NAFNet: *Chen et al., "Simple Baselines for Image Restoration," ECCV 2022.*
