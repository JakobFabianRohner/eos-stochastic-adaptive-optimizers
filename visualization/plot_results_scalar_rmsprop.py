import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ====================================
# Data Configuration
# ====================================

COLUMN_NAMES = [
    'epoch', 'step', 'batch_loss', 'full_loss', 'batch_lmax', 'lmax',
    'batch_sharpness', 'total_ghg', 'fisher_batch_eig', 'fisher_total_eig',
    'batch_sharpness_static', 'gni', 'full_acc', 'param_dist',
    'effective_lmax', 'effective_batch_sharpness', 'v_t', 'squared gradient', 'true_batch_sharpness', 'true_effective_batch_sharpness', 'momentum_effective_batch_sharpness', 'true_momentum_effective_batch_sharpness']


os.environ['RESULTS'] = "D:\\masterarbeit\\results"
if 'RESULTS' not in os.environ:
    raise ValueError("Please set the environment variable 'RESULTS'. Use 'export RESULTS=/path/to/results'")

RES_FOLDER = Path(os.environ.get('RESULTS'))

# ====================================
# Data Loading and Preprocessing
# ====================================

# Find the most recently created folder
most_recent_folder = None
most_recent_time = 0

for dataset_folder in RES_FOLDER.iterdir():
    if dataset_folder.is_dir():
        for run_folder in dataset_folder.iterdir():
            if run_folder.is_dir():
                folder_mtime = run_folder.stat().st_mtime
                if folder_mtime > most_recent_time:
                    most_recent_time = folder_mtime
                    most_recent_folder = run_folder

if most_recent_folder is None:
    raise ValueError("No run folders found in the results directory")

print(f"Using the most recent folder: {most_recent_folder}")

# Extract learning rate from folder name (fallback to 0.01 if parsing fails)
run_path = str(most_recent_folder)
try:
    lr_size = run_path.split('_')[-2][2:]
    lr = float(lr_size)
except ValueError:
    lr = 0.01

file_path = most_recent_folder / 'results.txt'
df = pd.read_csv(file_path, skiprows=4, sep=',', header=None, names=COLUMN_NAMES,
                 na_values=['nan'], skipinitialspace=True)

# ====================================
# Plot Setup and Configuration
# ====================================

# Create a 2x2 grid of subplots
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))

# ------------------------------------
# Plot 1: Loss (Top-Left)
# ------------------------------------
valid_loss = df[['step', 'full_loss']].dropna(how='any')
ax1.plot(valid_loss['step'], valid_loss['full_loss'], color='gray', label='Full Batch Loss', linewidth=1.5)

ax1.set_title('Training Loss', fontsize=12, pad=10)
ax1.set_ylabel('Loss')
ax1.set_yscale('log')  # This remains the only logarithmic scale
ax1.legend(loc='upper right', fontsize='small')
ax1.grid(True, linestyle='--', alpha=0.5)

# ------------------------------------
# Plot 2: Sharpness & Effective Sharpness (Top-Right)
# ------------------------------------
valid_sharpness = df[['step', 'lmax', 'effective_lmax']].dropna(how='any')

ax2.plot(valid_sharpness['step'], valid_sharpness['lmax'],
         label=r'Sharpness ($\lambda_{max}$)', color='red', linewidth=1.5, alpha=0.5)
ax2.plot(valid_sharpness['step'], valid_sharpness['effective_lmax'],
         label=r'Effective Sharpness', color='#1f77b4', linewidth=1.5)

# NEW: Plot true_batch_sharpness and true_effective_batch_sharpness
valid_batch_sharpness = df[['step', 'true_batch_sharpness', 'true_effective_batch_sharpness']].dropna(how='any')

ax2.plot(valid_batch_sharpness['step'], valid_batch_sharpness['true_batch_sharpness'],
         label='batch sharpness', color='orange', linewidth=1.5, alpha=0.5)
ax2.plot(valid_batch_sharpness['step'], valid_batch_sharpness['true_effective_batch_sharpness'],
         label='effective batch sharpness', color='purple', linewidth=1.5, alpha=0.7)

# Add horizontal line for stability threshold
ax2.axhline(y=2 / lr, color='black', linestyle='--', label=r'2/$\eta$ threshold')

ax2.set_title('Sharpness Metrics', fontsize=12, pad=10)
ax2.set_ylabel('Sharpness Value')
ax2.set_ylim(bottom=0)
ax2.legend(loc='upper right', fontsize='small')
ax2.grid(True, linestyle='--', alpha=0.5)

# ------------------------------------
# Plot 3: Gradient Norm & v_t (Bottom-Left)
# ------------------------------------
valid_grad_vt = df[['step', 'squared gradient', 'v_t']].dropna(how='any')

# Taking sqrt of 'squared gradient' to plot actual Gradient Norm
ax3.plot(valid_grad_vt['step'], np.sqrt(valid_grad_vt['squared gradient']),
         label='Gradient Norm', color='green', linewidth=1.5)
ax3.plot(valid_grad_vt['step'], valid_grad_vt['v_t'],
         label=r'$v_t$', color='red', linewidth=1.5, alpha=0.8)

ax3.set_title(r'Gradient Norm and $v_t$', fontsize=12, pad=10)
ax3.set_xlabel('Steps', fontsize=11)
ax3.set_ylabel('Magnitude')
# Removed log scale here
ax3.legend(loc='upper right', fontsize='small')
ax3.grid(True, linestyle='--', alpha=0.5)

# ------------------------------------
# Plot 4: Effective Stepsize (Bottom-Right)
# ------------------------------------
valid_vt = df[['step', 'v_t']].dropna(how='any')

# Calculate effective stepsize: eta / sqrt(v_t)
# Adding a small epsilon 1e-8 to prevent division by zero in case v_t = 0
eff_stepsize = lr / (np.sqrt(valid_vt['v_t']) + 1e-8)

ax4.plot(valid_vt['step'], eff_stepsize, label=r'Effective Stepsize', color='mediumvioletred', linewidth=1.5)

ax4.set_title(r'Effective Stepsize ($\eta / \sqrt{v_t}$)', fontsize=12, pad=10)
ax4.set_xlabel('Steps', fontsize=11)
ax4.set_ylabel('Stepsize')
# Removed log scale here
ax4.legend(loc='upper right', fontsize='small')
ax4.grid(True, linestyle='--', alpha=0.5)

# ====================================
# Display & Save Plot
# ====================================

plt.tight_layout()

# Save plot to img folder relative to the script
if '__file__' in globals():
    img_dir = Path(__file__).parent / 'img'
else:
    img_dir = Path.cwd() / 'img'

img_dir.mkdir(exist_ok=True)
save_path = img_dir / f"{most_recent_folder.name}_results_effective_overview.png"

plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to: {save_path}")

plt.show()