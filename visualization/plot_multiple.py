import sys
import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt
import numpy as np
import os
import re

# ====================================
# Configuration and Constants
# ====================================

COLUMN_NAMES = ['epoch', 'step', 'batch_loss', 'full_loss', 'batch_lmax', 'lmax', 'step_sharpness', 'total_ghg',
                'fisher_batch_eig',
                'fisher_total_eig', 'batch_sharpness_static', 'gni', 'full_acc', 'param_dist', 'effective_lmax',
                'effective_step_sharpness',
                'v_t', 'squared gradient', 'true_batch_sharpness', 'true_effective_batch_sharpness',
                'momentum_effective_batch_sharpness', 'true_momentum_effective_batch_sharpness']

# --- FILE SELECTION ---
# Specify up to 5 paths. Set unused ones to None.
file1 = None#"D:/masterarbeit/results/cifar10_mlp/20260401_1248_35_model-mlp_data-cifar10_lr0.00500_b16"
file2 = "D:/masterarbeit/results/cifar10_mlp/20260401_1526_13_model-mlp_data-cifar10_lr0.00666_b16"
file3 = "D:/masterarbeit/results/cifar10_mlp/20260312_2354_45_model-mlp_data-cifar10_lr0.01000_b16"
file4 = "D:/masterarbeit/results/cifar10_mlp/20260401_1400_08_model-mlp_data-cifar10_lr0.02000_b16"
file5 = "D:/masterarbeit/results/cifar10_mlp/20260401_1653_15_model-mlp_data-cifar10_lr0.04000_b16"

# For demonstration, if no files are set, we will look for the most recent one (fallback)
os.environ['RESULTS'] = "D:\\masterarbeit\\results"
RES_FOLDER = Path(os.environ.get('RESULTS'))

# --- PLOTTING TOGGLES ---
PLOT_NORMAL_SHARPNESS = False
PLOT_BATCH_SHARPNESS = True
PLOT_LOSS = False
PLOT_MSS_BOUNDARY = True

MSS_USED = "GD"  # Options: "GD" or "Adam"

# ====================================
# File Loading Logic
# ====================================

# Gather all explicitly defined files that are not None and convert them to Path objects!
target_files = [Path(f) for f in [file1, file2, file3, file4, file5] if f is not None]

# Fallback: If you didn't specify any files above, just grab the most recent one to prevent crashing
if not target_files:
    print("No specific files provided in file1-5. Falling back to the most recent run.")
    most_recent_time = 0
    most_recent_folder = None
    if RES_FOLDER.exists():
        for dataset_folder in RES_FOLDER.iterdir():
            if dataset_folder.is_dir():
                for run_folder in dataset_folder.iterdir():
                    if run_folder.is_dir():
                        folder_mtime = run_folder.stat().st_mtime
                        if folder_mtime > most_recent_time:
                            most_recent_time = folder_mtime
                            most_recent_folder = run_folder
        if most_recent_folder:
            target_files.append(most_recent_folder)

if not target_files:
    raise ValueError("No run folders found or specified.")

# ====================================
# Plot Setup
# ====================================

fig, ax1 = plt.subplots(figsize=(12, 7))
ax2 = ax1.twinx() if PLOT_LOSS else None

# Explicitly define your requested colors (using 'tab:' versions for slightly better, print-friendly shades)
custom_colors = ['tab:red', 'tab:green', 'tab:orange', 'tab:purple', 'tab:blue']

# Flag to ensure we only label the MSS boundary once in the legend
mss_labeled = False

# ====================================
# Iterating and Plotting
# ====================================

for i, folder_path in enumerate(target_files):
    folder_name = folder_path.name
    print(f"Processing run {i + 1}: {folder_name}")

    # Safely extract learning rate and batch size using Regex
    lr_match = re.search(r'_lr([0-9.]+)', folder_name)
    b_match = re.search(r'_b([0-9]+)', folder_name)

    lr = float(lr_match.group(1)) if lr_match else 0.01  # Default to 0.01 if missing
    batch_size = int(b_match.group(1)) if b_match else 16  # Default to 16 if missing

    # Read the data
    file_path = folder_path / 'results.txt'
    if not file_path.exists():
        print(f"Warning: {file_path} does not exist. Skipping.")
        continue

    df = pd.read_csv(file_path, skiprows=4, sep=',', header=None, names=COLUMN_NAMES,
                     na_values=['nan'], skipinitialspace=True)

    # Pick the color from the custom list
    color = custom_colors[i % len(custom_colors)]

    # Format the run label to just show eta using LaTeX formatting for matplotlib
    run_label = rf"$\eta={lr}$"

    # 1. Plot MSS Boundary
    if PLOT_MSS_BOUNDARY:
        if MSS_USED == "GD":
            threshold_val = 2 / lr
            mss_legend_label = r'MSS (2/$\eta$)'
        else:  # Adam
            threshold_val = (2 + 2 * 0.9) / (lr * (1 - 0.9))
            mss_legend_label = r'MSS ($\frac{2+2*\beta_1}{\eta(1-\beta_1)}$)'

        # If it's already been labeled, set label to "_nolegend_" so it doesn't duplicate
        current_label = mss_legend_label if not mss_labeled else "_nolegend_"

        ax1.axhline(y=threshold_val, color='black', linestyle='-.', label=current_label)
        mss_labeled = True

    # 2. Plot Normal Sharpness (lmax)
    if PLOT_NORMAL_SHARPNESS:
        valid_data_lmax = df[['step', 'lmax']].dropna()
        ax1.plot(valid_data_lmax['step'], valid_data_lmax['lmax'],
                 color=color, linestyle='-', linewidth=2, label=run_label)

    # 3. Plot Batch Sharpness
    if PLOT_BATCH_SHARPNESS:
        valid_data_batch = df[['step', 'true_batch_sharpness']].dropna()
        # If normal sharpness is also True, append to label to avoid confusion
        b_label = run_label if not PLOT_NORMAL_SHARPNESS else f"{run_label} (Batch)"
        ax1.plot(valid_data_batch['step'], valid_data_batch['true_batch_sharpness'],
                 color=color, linestyle='-', linewidth=2, label=b_label)

    # 4. Plot Loss (on secondary axis)
    if PLOT_LOSS and ax2 is not None:
        ax2.plot(df['step'], df['full_loss'].interpolate(),
                 color=color, linestyle=':', linewidth=2,
                 label=f"{run_label} Loss")

# ====================================
# Finalizing and Formatting
# ====================================

# Dynamic Title
if PLOT_NORMAL_SHARPNESS and PLOT_BATCH_SHARPNESS:
    ax1.set_title('Sharpness and Batch Sharpness for various learning rates')
elif PLOT_BATCH_SHARPNESS:
    ax1.set_title('Batch sharpness for various learning rates')
else:
    ax1.set_title('Sharpness for various learning rates')

ax1.set_xlabel('Steps')
ax1.set_ylabel('Sharpness')

# Set y-axis limit to 500 and create ticks every 50
ax1.set_ylim(0, 400)
ax1.set_yticks(np.arange(0, 401, 50))

if ax2:
    ax2.set_ylabel('Loss')
    ax2.set_yscale('log')
    ax2.set_ylim(1e-4, 1)

# Combine legends from both axes and place them outside the plot to avoid clutter
lines_1, labels_1 = ax1.get_legend_handles_labels()
if ax2:
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', bbox_to_anchor=(1.05, 1))
else:
    ax1.legend(loc='upper left', bbox_to_anchor=(1.05, 1))

# Adjust layout to fit the external legend
plt.tight_layout()

# Save plot
script_dir = Path(__file__).parent
img_dir = script_dir / 'img'
img_dir.mkdir(exist_ok=True)

# Create a clean filename summarizing the plotted metrics
metrics = []
if PLOT_NORMAL_SHARPNESS: metrics.append("sharp")
if PLOT_BATCH_SHARPNESS: metrics.append("batch")
if PLOT_LOSS: metrics.append("loss")
plot_filename = f"multi_run_comparison_{'_'.join(metrics)}.png"

save_path = img_dir / plot_filename
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Plot successfully saved to: {save_path}")