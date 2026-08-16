"""
generate_training_chart.py
Generates a PSNR convergence chart from actual training logs.
Run once locally: python generate_training_chart.py
Output: assets/training_convergence.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

os.makedirs('assets', exist_ok=True)

# Actual training data from the Colab run (width=64, 43M params)
epochs = list(range(1, 51))

psnr_values = [
    60.02, 60.16, 60.20, 60.63, 68.55, 70.57, 71.81, 73.06, 73.60, 73.88,  # 1-10
    68.97, 70.79, 71.19, 72.70, 72.30, 71.81, 71.30, 72.49, 73.55, 73.34,  # 11-20
    73.41, 73.84, 74.37, 74.42, 74.92, 74.93, 75.09, 75.19, 75.25, 75.29,  # 21-30
    72.63, 72.29, 72.50, 73.67, 73.33, 72.29, 73.48, 72.95, 72.71, 73.37,  # 31-40
    73.96, 74.28, 74.08, 74.99, 74.39, 74.54, 75.27, 75.39, 74.87, 74.82,  # 41-50
]

# Cosine restart boundaries (T0=10, T_mult=2)
restarts = [10, 30]

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')

# Grid
ax.grid(True, color='#30363d', linewidth=0.7, alpha=0.7)
ax.set_axisbelow(True)

# PSNR line
ax.plot(epochs, psnr_values, color='#58a6ff', linewidth=2.2, zorder=3, label='PSNR per Epoch')
ax.fill_between(epochs, psnr_values, 60, alpha=0.12, color='#58a6ff')

# Mark restart dips
for r in restarts:
    ax.axvline(x=r+1, color='#f0883e', linewidth=1.2, linestyle='--', alpha=0.7, zorder=2)
    ax.text(r+1.3, 61.2, f'LR Restart\n(Epoch {r+1})', color='#f0883e',
            fontsize=8, verticalalignment='bottom')

# Mark best PSNR point
best_epoch = psnr_values.index(max(psnr_values)) + 1
best_psnr = max(psnr_values)
ax.scatter([best_epoch], [best_psnr], color='#3fb950', s=90, zorder=5)
ax.annotate(f'Best: {best_psnr} dB\n(Epoch {best_epoch})',
            xy=(best_epoch, best_psnr),
            xytext=(best_epoch - 9, best_psnr - 2.5),
            fontsize=9, color='#3fb950',
            arrowprops=dict(arrowstyle='->', color='#3fb950', lw=1.3))

# Axes styling
ax.set_xlabel('Epoch', color='#8b949e', fontsize=11)
ax.set_ylabel('PSNR (dB, 255-scale)', color='#8b949e', fontsize=11)
ax.set_title('Training Convergence — LayerWise NAFNet (width=64, 43.09M params)\n'
             'SEMICON India Hackathon 2026 | KLA Track | SSTP Crusaders',
             color='#e6edf3', fontsize=12, pad=14)

ax.tick_params(colors='#8b949e')
for spine in ax.spines.values():
    spine.set_edgecolor('#30363d')

ax.set_xlim(1, 50)
ax.set_ylim(58, 77)
ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])

# Legend
patch1 = mpatches.Patch(color='#58a6ff', label='PSNR per Epoch')
patch2 = mpatches.Patch(color='#f0883e', label='Cosine LR Restart')
patch3 = mpatches.Patch(color='#3fb950', label=f'Best PSNR: {best_psnr} dB')
ax.legend(handles=[patch1, patch2, patch3], facecolor='#161b22', edgecolor='#30363d',
          labelcolor='#e6edf3', fontsize=9, loc='lower right')

plt.tight_layout()
plt.savefig('assets/training_convergence.png', dpi=150, bbox_inches='tight',
            facecolor='#0d1117')
print("Saved: assets/training_convergence.png")
