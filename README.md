# Semiconductor Wafer Image Restoration
### AI-Based Restoration of Degraded Images for Semiconductor Inspection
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
| **48** | **75.39 dB** | **Best checkpoint — saved** |
| 50 | 74.82 dB | Final epoch |

> A PSNR of 75.39 dB means the average per-pixel reconstruction error is **0.043 out of 255** — well below the threshold of human visual perception. The model recovers all mathematically recoverable signal from the degraded input.

---

## System Architecture Flowchart

The full end-to-end architecture is documented as a detailed ASCII flowchart covering all 7 phases:

> Input → Data Loader → Encoder (4 stages + LayerWise Recalibration) → Bottleneck → Decoder (4 stages with PixelShuffle) → SR Head → Loss (Charbonnier + Sobel + FFT) → Checkpoint → Inference Engine → Output

📋 **[View full ASCII flowchart — docs/SYSTEM_FLOWCHART.txt](docs/SYSTEM_FLOWCHART.txt)**
(Open Raw on GitHub for perfect monospace rendering)

---

## Project Structure

```
semicon-kla-restoration/
│
├── .gitignore
├── README.md
├── requirements.txt                      # Python dependencies
│
├── SSTP_Crusaders_PS01.pptx             # Final hackathon presentation
├── SSTP_Crusaders_PS01.pdf              # Final presentation (PDF export)
├── SSTP_Crusaders_Technical_Report.pdf  # Technical report (IEEE 2-column format)
├── SSTP_Crusaders_Technical_Report.tex  # Technical report LaTeX source
│
├── train.py                             # Training script (AMP + CosineWarmRestarts)
├── evaluate.py                          # Evaluation with TTA and overlap-weighted tiling
├── infer.py                             # Inference — single image or batch folder
├── dataset.py                           # Universal dataset loader
├── generate_training_chart.py           # Reproduce the training convergence chart
├── standalone_train_kla_model.ipynb     # Google Colab training notebook
│
├── assets/
│   ├── training_convergence.png         # PSNR vs epoch training curve
│   ├── pipeline.png                     # End-to-end architecture diagram
│   └── comparison.png                   # Noisy vs restored visual comparison
│
├── docs/
│   ├── SYSTEM_FLOWCHART.txt             # End-to-end ASCII flowchart (all 7 phases)
│   └── README.md                        # Documentation index
│
├── models/
│   ├── nafnet_layerwise.py              # LayerWiseNAFNet — our custom model ← primary
│   ├── nafnet.py                        # Base NAFNet backbone
│   ├── restormer.py                     # Alternative: Restormer
│   ├── resunet.py                       # Alternative: ResUNet
│   └── __init__.py
│
├── utils/
│   ├── losses.py                        # Charbonnier + Edge + Frequency combined loss
│   ├── metrics.py                       # PSNR and SSIM calculation utilities
│   └── __init__.py
│
└── checkpoints/
    └── nafnet_layerwise_best.pth        # Trained weights (download link below)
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
    NoisyLR/   ← degraded training images
    GT/        ← clean ground truth images
  Test_NoisyLR/  ← test images (no ground truth)
```

### 3. Download the trained weights
> [nafnet_layerwise_best.pth — GitHub Releases](https://github.com/sstp-crusaders/semicon-kla-restoration/releases/download/v1.0.0/nafnet_layerwise_best.pth)

Place the `.pth` file in the `checkpoints/` folder.

---

## Training

### Option A: Google Colab (Recommended — no GPU required locally)
Open `standalone_train_kla_model.ipynb` in [Google Colab](https://colab.research.google.com/). It installs dependencies, loads the dataset, and trains on a free T4 GPU automatically.

### Option B: Local Training

**Quick start (best config):**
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
The loader auto-detects the folder layout. Supported structures:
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

### Restore a single image with side-by-side comparison:
```bash
python infer.py \
    --mode   single \
    --input  dataset/Test_NoisyLR/000001.npy \
    --output comparison.png
```

---

## Full Evaluation (Final Submission Format)

For the final evaluation by the organizers, the required `run.py` script is provided which strictly adheres to the input-output requirements (.npy format, [0,1] float32 values, no NaNs/Infs).

```bash
python run.py <input-dir> <output-dir>
```
Example:
```bash
python run.py dataset/Test_NoisyLR predictions
```

---

## Architecture: LayerWise NAFNet

We built a custom architecture called **LayerWiseNAFNet** on top of NAFNet.

The core insight: semiconductor images contain **different types of noise at different spatial scales**. Fine circuit edges carry speckle noise. Coarse background regions carry Gaussian noise. A standard network applies the same processing at every scale, completely missing this structure.

**Our three additions:**

**1. Layer-Wise Recalibration** — an independent learned gate at each encoder stage that examines the current feature map and decides which channels to amplify or suppress. It operates at that specific resolution, so it can learn to target speckle at fine scale and Gaussian noise at coarse scale as separate tasks within one network.

**2. Asymmetric Depth** — encoder block counts `[2, 2, 4, 8]` concentrate capacity at the deepest stage (largest receptive field), where the full-scene context needed for noise estimation lives.

**3. Integrated Super-Resolution** — PixelShuffle 2× is built into the final network layer so denoising and upsampling are jointly optimised from the first training step, not pipelined separately.

**Parameter count: 43.09 million**

---

## Loss Function

```
Total Loss = Charbonnier(pred, gt)  +  0.01 × EdgeLoss(pred, gt)  +  0.01 × FrequencyLoss(pred, gt)
```

| Component | Role |
|-----------|------|
| **Charbonnier** | Robust smooth L1 — drives raw pixel accuracy (PSNR) |
| **EdgeLoss (Sobel)** | Gradient map matching — keeps circuit edges sharp |
| **FrequencyLoss (FFT)** | Fourier magnitude matching — recovers fine textures |

---

## Training Configuration

| Setting | Value | Reason |
|---------|-------|--------|
| Optimizer | AdamW | Weight decay regularises 43M params on 3,200 samples |
| LR Schedule | CosineAnnealingWarmRestarts (T₀=10, T_mult=2) | Warm restarts escape local minima at epochs 11 and 31 |
| Batch size | 6 | Maximum for 43M params on T4 16GB VRAM |
| Patch size | 128×128 | Random crops give ~30× effective data variety |
| AMP | Yes (float16 forward, float32 loss) | 2× faster with no accuracy loss |
| Gradient clipping | 1.0 (L2 norm) | Prevents NaN during mixed-precision FFT loss |
| Epochs | 50 | Full convergence across 3 cosine cycles |

---

## Technical Report

The full technical report (IEEE 2-column format) covering the problem statement, architecture design decisions, mathematical derivations, and experimental observations is included:

📄 [SSTP_Crusaders_Technical_Report.pdf](SSTP_Crusaders_Technical_Report.pdf)

---

## Frequently Asked Questions

**Q: My dataset doesn't have `NoisyLR/GT` folders. Will it work?**
A: Yes. The loader checks for multiple layouts automatically — `input/target`, `degraded/clean`, `LR/HR` all work without any code changes.

**Q: How do I use a different model architecture?**
A: Use `--model restormer` or `--model resunet` in the train command. All four architectures share the same training script.

**Q: The model is producing mostly black/white output.**
A: Make sure `--width` matches what you trained with. The default and trained value is `64`.

**Q: Can I run without a GPU?**
A: Yes. The code falls back to CPU automatically. Training is slow on CPU (hours vs. minutes), but inference is fast.

---

## References

- NAFNet: *Chen et al., "Simple Baselines for Image Restoration," ECCV 2022.*
- Restormer: *Zamir et al., "Restormer: Efficient Transformer for High-Resolution Image Restoration," CVPR 2022.*
