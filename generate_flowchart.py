"""
generate_flowchart.py
Generates a complete end-to-end system flowchart for LayerWise NAFNet.
Run once: python generate_flowchart.py
Output: assets/system_flowchart.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np
import os

os.makedirs('assets', exist_ok=True)

fig, ax = plt.subplots(figsize=(20, 28))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')
ax.set_xlim(0, 20)
ax.set_ylim(0, 28)
ax.axis('off')

# ── Color Palette ──────────────────────────────────────────
C_INPUT    = '#1f4068'   # deep blue
C_PREPROC  = '#1b262c'   # dark slate
C_ENC      = '#0e3460'   # encoder blue
C_BOTTLENECK = '#3d0e61' # bottleneck purple
C_DEC      = '#0e4d2e'   # decoder green
C_LOSS     = '#4d2e0e'   # loss orange
C_OUTPUT   = '#1a3d1a'   # output green
C_INFER    = '#2e1a4d'   # inference purple
C_BORDER   = '#30363d'
C_TEXT     = '#e6edf3'
C_SUB      = '#8b949e'
C_ARROW    = '#58a6ff'
C_GREEN    = '#3fb950'
C_ORANGE   = '#f0883e'
C_PURPLE   = '#bc8cff'
C_RED      = '#ff7b72'

def box(ax, x, y, w, h, color, border='#58a6ff', lw=1.5, radius=0.25):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle=f"round,pad=0.05,rounding_size={radius}",
                          facecolor=color, edgecolor=border, linewidth=lw, zorder=3)
    ax.add_patch(rect)
    return rect

def label(ax, x, y, text, size=9, color=C_TEXT, weight='normal', ha='center', va='center'):
    ax.text(x, y, text, fontsize=size, color=color, ha=ha, va=va,
            fontweight=weight, zorder=4)

def sublabel(ax, x, y, text, size=7.5, color=C_SUB):
    ax.text(x, y, text, fontsize=size, color=color, ha='center', va='center', zorder=4,
            style='italic')

def arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.8, style='->', head=12):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=f'->', color=color,
                                lw=lw, mutation_scale=head),
                zorder=2)

def section_bg(ax, x, y, w, h, color, label_text, label_color='#ffffff', alpha=0.13):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.1,rounding_size=0.3",
                          facecolor=color, edgecolor=label_color,
                          linewidth=1, alpha=alpha, zorder=1)
    ax.add_patch(rect)
    ax.text(x + 0.2, y + h - 0.3, label_text, fontsize=8,
            color=label_color, alpha=0.7, fontweight='bold', zorder=2)

# ══════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════
ax.text(10, 27.5, 'LayerWise NAFNet — End-to-End System Flowchart',
        fontsize=15, color='#e6edf3', ha='center', va='center', fontweight='bold', zorder=5)
ax.text(10, 27.1, 'SSTP Crusaders | SEMICON India Hackathon 2026 | KLA Track',
        fontsize=9.5, color=C_SUB, ha='center', va='center', zorder=5)
ax.axhline(26.8, color='#30363d', linewidth=0.7)

# ══════════════════════════════════════════════════════════
# PHASE 1: INPUT
# ══════════════════════════════════════════════════════════
section_bg(ax, 0.5, 24.8, 19, 1.8, '#1f4068', 'PHASE 1 — INPUT', '#58a6ff')

box(ax, 5, 25.7, 5.5, 1.0, C_INPUT, '#58a6ff', lw=2)
label(ax, 5, 25.85, 'Wafer Scan (Raw Input)', size=10, weight='bold')
sublabel(ax, 5, 25.55, '128 × 128 px | Grayscale | Mixed Noise (Poisson + Gaussian)')

box(ax, 15, 25.7, 5.5, 1.0, C_INPUT, '#58a6ff', lw=2)
label(ax, 15, 25.85, 'Ground Truth (Training Only)', size=10, weight='bold')
sublabel(ax, 15, 25.55, '256 × 256 px | Clean | Captured by high-fidelity optics')

arrow(ax, 7.75, 25.7, 9.2, 25.7, color='#f0883e')
ax.text(8.5, 25.82, 'paired', fontsize=7.5, color=C_ORANGE, ha='center')
arrow(ax, 10.8, 25.7, 12.25, 25.7, color='#f0883e')

# ══════════════════════════════════════════════════════════
# PHASE 2: DATA LOADER
# ══════════════════════════════════════════════════════════
section_bg(ax, 0.5, 22.7, 19, 1.8, '#1b262c', 'PHASE 2 — DATA LOADING & AUGMENTATION', '#8b949e')

box(ax, 10, 23.6, 9, 1.0, C_PREPROC, '#8b949e', lw=1.5)
label(ax, 10, 23.78, 'UniversalRestorationDataset', size=10, weight='bold')
sublabel(ax, 10, 23.48, 'Auto-detects layout | Random 128px crop | 8-way augment (rot × flip) | Normalise [0,1]')

arrow(ax, 10, 25.2, 10, 24.1)

# ══════════════════════════════════════════════════════════
# PHASE 3: NETWORK ARCHITECTURE
# ══════════════════════════════════════════════════════════
section_bg(ax, 0.5, 13.8, 19, 8.6, '#0e3460', 'PHASE 3 — LAYERWISE NAFNET ARCHITECTURE (43.09M Params)', '#58a6ff', alpha=0.1)

# -- Intro conv --
box(ax, 10, 22.5, 7, 0.75, '#163d6b', '#58a6ff')
label(ax, 10, 22.5, 'Intro Conv  3×3  |  1ch → 64ch', size=9)
arrow(ax, 10, 23.1, 10, 22.88)

# -- Encoder --
enc_data = [
    (10, 21.5, '64ch', 'ENCODER Stage 1', '2 × NAFBlock(64)  +  LayerWise Recalibration', '64ch → 128ch  (Strided Conv 2×2)'),
    (10, 20.3, '128ch', 'ENCODER Stage 2', '2 × NAFBlock(128)  +  LayerWise Recalibration', '128ch → 256ch  (Strided Conv 2×2)'),
    (10, 19.1, '256ch', 'ENCODER Stage 3', '4 × NAFBlock(256)  +  LayerWise Recalibration', '256ch → 512ch  (Strided Conv 2×2)'),
    (10, 17.9, '512ch', 'ENCODER Stage 4', '8 × NAFBlock(512)  +  LayerWise Recalibration', '512ch → 1024ch  (Strided Conv 2×2)'),
]

for x, y, ch, title, desc, down in enc_data:
    box(ax, x, y, 13, 0.85, C_ENC, '#388bfd', lw=1.5)
    label(ax, x, y + 0.22, title, size=9, weight='bold', color='#79c0ff')
    sublabel(ax, x, y - 0.04, desc)
    # down arrow label
    ax.text(10, y - 0.52, down, fontsize=7.5, color=C_ORANGE, ha='center', zorder=4)
    arrow(ax, 10, y - 0.43, 10, y - 0.68)

# Skip connection brackets
for y, skip_y in [(21.5, None), (20.3, None), (19.1, None), (17.9, None)]:
    ax.annotate('', xy=(17.5, y + 0.42), xytext=(17.5, y - 0.42),
                arrowprops=dict(arrowstyle='-', color='#f0883e', lw=1, linestyle='dashed'),
                zorder=2)
ax.text(17.6, 19.7, 'skip\nconnections', fontsize=7, color=C_ORANGE, ha='left', va='center', zorder=4)

# -- Bottleneck --
box(ax, 10, 16.6, 13, 0.9, C_BOTTLENECK, '#bc8cff', lw=2)
label(ax, 10, 16.73, 'BOTTLENECK', size=10, weight='bold', color='#d2a8ff')
sublabel(ax, 10, 16.48, '2 × NAFBlock(1024)  +  LayerWise Recalibration  |  Largest Receptive Field')

# NAFBlock detail callout
box(ax, 3, 18.5, 3.5, 2.5, '#161b22', '#8b949e', lw=1, radius=0.15)
label(ax, 3, 19.9, 'NAFBlock Detail', size=8, weight='bold', color='#e6edf3')
ax.text(3, 19.55, 'LayerNorm → Conv1×1', fontsize=7, color=C_SUB, ha='center', zorder=4)
ax.text(3, 19.25, '→ DepthwiseConv → SimpleGate', fontsize=7, color=C_SUB, ha='center', zorder=4)
ax.text(3, 18.95, '→ SCA → Conv1×1  (β-scale)', fontsize=7, color=C_SUB, ha='center', zorder=4)
ax.text(3, 18.65, '+ FFN branch (γ-scale)', fontsize=7, color=C_SUB, ha='center', zorder=4)
ax.text(3, 18.35, 'Residual: x = x + out', fontsize=7, color=C_SUB, ha='center', zorder=4)
# connector to encoder
ax.annotate('', xy=(3.5, 19.7), xytext=(3.5, 21.0),
            arrowprops=dict(arrowstyle='->', color='#8b949e', lw=0.8, linestyle='dashed'), zorder=2)

# LayerWiseRecalibration detail callout
box(ax, 17, 19.0, 3.5, 2.0, '#161b22', '#8b949e', lw=1, radius=0.15)
label(ax, 17, 20.1, 'LayerWiseRecalib.', size=8, weight='bold', color='#e6edf3')
ax.text(17, 19.75, 'AdaptiveAvgPool2d(1)', fontsize=7, color=C_SUB, ha='center', zorder=4)
ax.text(17, 19.45, '→ Conv1×1 (ch → ch//4)', fontsize=7, color=C_SUB, ha='center', zorder=4)
ax.text(17, 19.15, '→ GELU → Conv1×1', fontsize=7, color=C_SUB, ha='center', zorder=4)
ax.text(17, 18.85, '→ Sigmoid gate × X', fontsize=7, color=C_SUB, ha='center', zorder=4)

# -- Decoder --
dec_data = [
    (10, 15.4, 'DECODER Stage 4', 'PixelShuffle(2) Up  +  Skip Add  +  2 × NAFBlock(512)'),
    (10, 14.5, 'DECODER Stage 3', 'PixelShuffle(2) Up  +  Skip Add  +  2 × NAFBlock(256)'),
    (10, 13.6, 'DECODER Stage 2', 'PixelShuffle(2) Up  +  Skip Add  +  2 × NAFBlock(128)'),
    (10, 12.7, 'DECODER Stage 1', 'PixelShuffle(2) Up  +  Skip Add  +  2 × NAFBlock(64)'),
]

arrow(ax, 10, 16.15, 10, 15.85)
for i, (x, y, title, desc) in enumerate(dec_data):
    box(ax, x, y, 13, 0.75, C_DEC, '#3fb950', lw=1.5)
    label(ax, x, y + 0.18, title, size=9, weight='bold', color='#56d364')
    sublabel(ax, x, y - 0.08, desc)
    if i < len(dec_data) - 1:
        arrow(ax, 10, y - 0.38, 10, y - 0.62, color=C_GREEN)

# -- SR Head --
box(ax, 10, 11.85, 9, 0.75, '#163d3d', '#3fb950', lw=2)
label(ax, 10, 11.85, 'SR Head:  Conv(64→256)  +  PixelShuffle(2)  +  EndingConv(→1ch)', size=9, weight='bold', color='#3fb950')
arrow(ax, 10, 12.33, 10, 12.15, color=C_GREEN)

# ══════════════════════════════════════════════════════════
# PHASE 4: LOSS COMPUTATION (TRAINING)
# ══════════════════════════════════════════════════════════
section_bg(ax, 0.5, 9.5, 19, 2.0, '#4d2e0e', 'PHASE 4 — LOSS & BACKPROPAGATION (TRAINING)', C_ORANGE, alpha=0.12)

arrow(ax, 10, 11.47, 10, 11.3, color=C_ORANGE)

box(ax, 4.5, 10.55, 5, 0.75, '#2d1a06', C_ORANGE)
label(ax, 4.5, 10.7, 'Charbonnier Loss', size=9, color=C_ORANGE, weight='bold')
sublabel(ax, 4.5, 10.43, 'sqrt((pred-gt)^2 + eps^2)  — Pixel accuracy')

box(ax, 10, 10.55, 5, 0.75, '#2d1a06', C_ORANGE)
label(ax, 10, 10.7, 'Sobel Edge Loss  (×0.01)', size=9, color=C_ORANGE, weight='bold')
sublabel(ax, 10, 10.43, 'L1 on gradient maps  — Edge sharpness')

box(ax, 15.5, 10.55, 5, 0.75, '#2d1a06', C_ORANGE)
label(ax, 15.5, 10.7, 'FFT Freq. Loss  (×0.01)', size=9, color=C_ORANGE, weight='bold')
sublabel(ax, 15.5, 10.43, '|rfft2(pred)| vs |rfft2(gt)|  — Texture')

# Combined loss arrow pointing down
arrow(ax, 10, 10.17, 10, 9.9, color=C_ORANGE)
box(ax, 10, 9.65, 8, 0.55, '#3d1f06', C_ORANGE, lw=2)
label(ax, 10, 9.65, 'Total Loss = Charb + 0.01 × Edge + 0.01 × FFT  →  AMP Backprop → AdamW Update', size=8.2, color=C_ORANGE)

# ══════════════════════════════════════════════════════════
# PHASE 5: CHECKPOINT
# ══════════════════════════════════════════════════════════
section_bg(ax, 0.5, 7.7, 19, 1.6, '#163d1a', 'PHASE 5 — CHECKPOINT MANAGEMENT', C_GREEN, alpha=0.12)

box(ax, 6.5, 8.55, 5.5, 0.85, '#0e2e14', C_GREEN, lw=2)
label(ax, 6.5, 8.7, 'Best Checkpoint', size=10, weight='bold', color=C_GREEN)
sublabel(ax, 6.5, 8.43, 'nafnet_layerwise_best.pth  |  Saved when PSNR improves')

box(ax, 13.5, 8.55, 5.5, 0.85, '#0e2e14', C_GREEN, lw=1.5)
label(ax, 13.5, 8.7, 'CosineAnnealingWarmRestarts', size=9.5, weight='bold', color=C_GREEN)
sublabel(ax, 13.5, 8.43, 'T0=10, T_mult=2  |  Restarts at Epoch 11 & 31')

arrow(ax, 10, 9.37, 10, 8.98, color=C_GREEN)
ax.text(10.15, 9.18, 'best epoch\n(Ep.48 = 75.39 dB)', fontsize=7, color=C_GREEN, ha='left', zorder=4)

# ══════════════════════════════════════════════════════════
# PHASE 6: INFERENCE ENGINE
# ══════════════════════════════════════════════════════════
section_bg(ax, 0.5, 5.0, 19, 2.4, '#2e1a4d', 'PHASE 6 — INFERENCE ENGINE (PRODUCTION)', C_PURPLE, alpha=0.12)

box(ax, 4, 6.6, 4.5, 0.8, '#1a0e30', C_PURPLE)
label(ax, 4, 6.75, 'Auto-Format Detection', size=9, weight='bold', color=C_PURPLE)
sublabel(ax, 4, 6.48, '.npy / .png / .tif / 8-16 bit')

box(ax, 10, 6.6, 4.5, 0.8, '#1a0e30', C_PURPLE)
label(ax, 10, 6.75, 'Sliding Window Tiling', size=9, weight='bold', color=C_PURPLE)
sublabel(ax, 10, 6.48, '128px tiles + 16px overlap\nHanning cosine blend')

box(ax, 16, 6.6, 4.5, 0.8, '#1a0e30', C_PURPLE)
label(ax, 16, 6.75, '8× Test-Time Augment.', size=9, weight='bold', color=C_PURPLE)
sublabel(ax, 16, 6.48, '4 rots × 2 flips → average\n+0.3–0.5 dB PSNR boost')

arrow(ax, 4, 7.12, 4, 7.75, color=C_PURPLE)
arrow(ax, 4.8, 7.38, 7.75, 7.12, color=C_PURPLE)
arrow(ax, 10, 7.12, 10, 7.75, color=C_PURPLE)
arrow(ax, 12.25, 7.12, 13.75, 7.12, color=C_PURPLE)
arrow(ax, 14.5, 7.12, 16, 7.12, color=C_PURPLE)

box(ax, 10, 5.6, 13, 0.75, '#1a0e30', C_PURPLE, lw=2)
label(ax, 10, 5.75, 'evaluate.py  →  Auto-SR-Scale Detection  →  Output .npy + .png', size=9, color=C_PURPLE, weight='bold')
sublabel(ax, 10, 5.45, 'Probes model with 16×16 dummy → detects SR scale → tiles & blends full wafer image')

arrow(ax, 4, 6.2, 4, 5.98, color=C_PURPLE)
arrow(ax, 10, 6.2, 10, 5.98, color=C_PURPLE)
arrow(ax, 16, 6.2, 16, 5.98, color=C_PURPLE)

# ══════════════════════════════════════════════════════════
# PHASE 7: OUTPUT
# ══════════════════════════════════════════════════════════
section_bg(ax, 0.5, 3.1, 19, 1.65, '#0e2e14', 'PHASE 7 — FINAL OUTPUT', C_GREEN, alpha=0.12)

arrow(ax, 10, 5.22, 10, 4.65, color=C_GREEN)

box(ax, 6, 4.12, 5.5, 0.85, '#0e2e14', C_GREEN, lw=2)
label(ax, 6, 4.28, 'Restored Image (.npy)', size=10, weight='bold', color=C_GREEN)
sublabel(ax, 6, 4.0, '256 × 256 px | uint8 | For evaluation')

box(ax, 13, 4.12, 5.5, 0.85, '#0e2e14', C_GREEN, lw=2)
label(ax, 13, 4.28, 'Visual Preview (.png)', size=10, weight='bold', color=C_GREEN)
sublabel(ax, 13, 4.0, '256 × 256 px | Side-by-side comparison')

arrow(ax, 9.5, 4.55, 7, 4.55)
arrow(ax, 10.5, 4.55, 13, 4.55)

# ══════════════════════════════════════════════════════════
# METRICS BOX
# ══════════════════════════════════════════════════════════
box(ax, 10, 2.5, 18, 1.1, '#161b22', '#58a6ff', lw=2)
label(ax, 10, 2.67, 'KEY RESULTS', size=11, weight='bold', color='#58a6ff')
ax.text(3, 2.4, 'Model: LayerWise NAFNet', fontsize=9, color=C_TEXT, ha='left', zorder=4)
ax.text(3, 2.18, 'Params: 43.09M  |  GPU: NVIDIA T4 16GB', fontsize=8.5, color=C_SUB, ha='left', zorder=4)
ax.text(10, 2.4, 'Best PSNR: 75.39 dB  (Epoch 48/50)', fontsize=9, color=C_GREEN, ha='center', weight='bold', zorder=4)
ax.text(10, 2.18, 'Pixel Error: 0.043 / 255  |  Training: ~100 min on T4', fontsize=8.5, color=C_SUB, ha='center', zorder=4)
ax.text(17, 2.4, 'TTA: 8× augmentation', fontsize=9, color=C_TEXT, ha='right', zorder=4)
ax.text(17, 2.18, 'Inference: <5 ms/image', fontsize=8.5, color=C_SUB, ha='right', zorder=4)

# ── bottom note ─────────────────────────────────────────
ax.text(10, 1.1,
        'Each blue encoder stage produces a skip connection (orange dashed line) that is added back in the corresponding decoder stage.\n'
        'The LayerWise Recalibration gate at each encoder depth independently suppresses noise-dominated channels before downsampling.',
        fontsize=7.8, color=C_SUB, ha='center', va='center', zorder=4, wrap=True)

plt.tight_layout(pad=0.2)
plt.savefig('assets/system_flowchart.png', dpi=150, bbox_inches='tight',
            facecolor='#0d1117')
print("Saved: assets/system_flowchart.png")
