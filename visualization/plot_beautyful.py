import sys
import pandas as pd
from pathlib import Path
# import plotly.express as px
from matplotlib import pyplot as plt
import numpy as np
from collections import OrderedDict
import os

# ====================================
# Configuration and Constants
# ====================================

# Column names for the results CSV file
COLUMN_NAMES = ['epoch', 'step', 'batch_loss', 'full_loss', 'batch_lmax', 'lmax', 'step_sharpness', 'total_ghg', 'fisher_batch_eig',
                'fisher_total_eig', 'batch_sharpness_static', 'gni', 'full_acc', 'param_dist', 'effective_lmax', 'effective_step_sharpness',
                'v_t', 'squared gradient', 'true_batch_sharpness', 'true_effective_batch_sharpness', 'momentum_effective_batch_sharpness', 'true_momentum_effective_batch_sharpness']

os.environ['RESULTS'] = "D:\\masterarbeit\\results"
# Check required environment variables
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

path = most_recent_folder
# Uncomment the line below to manually override the path
#path = Path("D:/masterarbeit/results/cifar10_mlp/20260312_2354_45_model-mlp_data-cifar10_lr0.01000_b16")
# Updated print statement to reflect the active path
print(f"Using the folder: {path}")

# Read the specific run data
run_path = str(path)
batch_size = int(run_path.split('_')[-1][1:])  # Extract batch size from folder name

file_path = path / 'results.txt'
df = pd.read_csv(file_path, skiprows=4, sep=',', header=None, names=COLUMN_NAMES, na_values=['nan'],
                 skipinitialspace=True)

# Extract learning rate from folder name
lr_size = run_path.split('_')[-2][2:]
lr = float(lr_size)

# Extract model name from folder path
model_name = run_path.split('/')[0].split('_')[1:]
model_name = '_'.join(model_name)

also_plot_effective = False

plot_loss = True
plot_lambda_max = True
plot_step_sharpness = True
plot_step_sharpness_average = False
plot_batch_sharpness = True
plot_batch_sharpness_average = True
plot_momentum = False # NEW: Toggle for plotting momentum metrics
MSS_used = "GD"
#MSS_used = "Adam"


# ===================================
# Plot Setup and Configuration
# ====================================
# Create the main plot
fig, ax = plt.subplots(figsize=(10, 5))

# Determine threshold label dynamically based on MSS_used
threshold_label = r'$\frac{2+2*\beta_1}{\eta(1-\beta_1)}$' if MSS_used == "Adam" else r'2/$\eta$'

if MSS_used == "GD":
    # Add horizontal line for stability threshold (2/η)
    ax.axhline(y=2 / lr, color='black', linestyle='--', label=threshold_label)
if MSS_used == "Adam":
    ax.axhline(y=(2 + 2 * 0.9) / (lr * (1 - 0.9)), color='black', linestyle='--', label=threshold_label)
    # with lr = 0.005 annd beta=0.9 normal EoS would be 400, but this is 7600

if plot_step_sharpness:
    # Plot individual step sharpness values (scattered points)
    ax.scatter(df['step'],
               df['step_sharpness'], label='step sharpness', color='mediumorchid', alpha=0.2, s=2)

if plot_step_sharpness_average:
    # Calculate averaging window based on dataset size and batch size
    dataset_size = 8192
    steps_in_epoch = dataset_size // batch_size
    average_over = steps_in_epoch * int(np.sqrt(batch_size))

    # Compute rolling average of batch sharpness for smoother visualization
    df['step_sharpness_avg'] = (df['step_sharpness']).rolling(window=average_over, min_periods=1, center=True).mean()
    ax.plot(df['step'], df['step_sharpness_avg'], color='#2ca02c', label='step sharpness average', linewidth=1.5)

if plot_batch_sharpness:
    # Plot the averaged batch sharpness
    valid_data_true_batch_sharpness = df[['step', 'true_batch_sharpness']].dropna()
    ax.plot(valid_data_true_batch_sharpness['step'], valid_data_true_batch_sharpness['true_batch_sharpness'],
            color='mediumpurple', alpha=0.6, label='batch sharpness', linewidth=1.5)

if plot_batch_sharpness_average:
    # Calculate averaging window based on dataset size and batch size
    dataset_size = 8192
    steps_in_epoch = dataset_size // batch_size
    average_over = steps_in_epoch * int(np.sqrt(batch_size)) * 2

    # Compute rolling average of batch sharpness for smoother visualization
    df['true_batch_sharpness_avg'] = (df['true_batch_sharpness']).rolling(window=average_over, min_periods=1,
                                                                          center=True).mean()
    ax.plot(df['step'], df['true_batch_sharpness_avg'], color='purple', label='batch sharpness rolling average',
            linewidth=1.5)

if plot_lambda_max:
    # Filter out NaN values for clean plotting
    valid_data = df[['step', 'lmax']].dropna()

    # Plot full dataset lambda max
    ax.plot(valid_data['step'],
            valid_data['lmax'],
            label=r'sharpness',
            color='#1f77b4',
            linewidth=1.5)


# 1. Extract the handles and labels for standard plot
handles, labels = ax.get_legend_handles_labels()

# 2. Define desired order for standard plot dynamically based on flags
desired_order_standard = [threshold_label]
if plot_step_sharpness:
    desired_order_standard.append('step sharpness')
if plot_step_sharpness_average:
    desired_order_standard.append('step sharpness average')
if plot_lambda_max:
    desired_order_standard.append('sharpness')
if plot_batch_sharpness:
    desired_order_standard.append('batch sharpness')
if plot_batch_sharpness_average:
    desired_order_standard.append('batch sharpness rolling average')

# 3. Create new lists for the reordered handles and labels
reordered_handles_standard = []
reordered_labels_standard = []

# 4. Safely map them according to your desired_order list
for item in desired_order_standard:
    if item in labels:
        idx = labels.index(item)
        reordered_handles_standard.append(handles[idx])
        reordered_labels_standard.append(labels[idx])

# Catch any leftover items
for h, l in zip(handles, labels):
    if l not in reordered_labels_standard:
        reordered_handles_standard.append(h)
        reordered_labels_standard.append(l)

# 5. Plot the legend with the new order
ax.legend(reordered_handles_standard, reordered_labels_standard, loc='upper left')

ax.set_title('Evolution of sharpness values')
ax.set_xlabel('steps')

# ====================================
# Secondary Axes: Accuracy and Loss
# ====================================

if plot_loss:
    # Add second y-axis for loss
    ax2 = ax.twinx()
    ax2.plot(df['step'], df['full_loss'].interpolate(),
             color='gray', label='full batch loss',
             alpha=1)

    # Configure loss axis
    ax2.set_ylabel('Loss')
    ax2.set_yscale('log')  # Log scale for loss visualization
    ax2.set_ylim(1e-4, 1)
    ax2.legend(loc='upper right')

# ====================================
# Display Plot
# ====================================
# Save plot to img folder in the same directory as this script
script_dir = Path(__file__).parent
img_dir = script_dir / 'img'
img_dir.mkdir(exist_ok=True)

# UPDATED: Use path.name instead of most_recent_folder.name
plot_filename = f"{path.name}_results.png"
save_path = img_dir / plot_filename

plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to: {save_path}")

if also_plot_effective:
    fig, ax = plt.subplots(figsize=(10, 5))

    if MSS_used == "GD":
        # Add horizontal line for stability threshold (2/η)
        ax.axhline(y=2 / lr, color='black', linestyle='--', label=threshold_label)
        ax.set_ylim(0, 2 / lr * 3)

    if MSS_used == "Adam":
        ax.axhline(y=(2 + 2 * 0.9) / (lr * (1 - 0.9)), color='black', linestyle='--',
                   label=threshold_label)
        ax.set_ylim(0, (2 + 2 * 0.9) / (lr * (1 - 0.9)) * 2)

    if plot_step_sharpness:
        # Plot individual step sharpness values (scattered points)
        ax.scatter(df['step'],
                   df['effective_step_sharpness'], label='effective step sharpness', color='mediumorchid', alpha=0.2,
                   s=2)

        if plot_momentum:
            # NEW: Momentum effective step sharpness (scatter - LIME GREEN)
            ax.scatter(df['step'],
                       df['momentum_effective_batch_sharpness'], label='momentum effective step sharpness',
                       color='limegreen',
                       alpha=0.2, s=2)

    if plot_step_sharpness_average:
        # Calculate averaging window based on dataset size and batch size
        dataset_size = 8192
        steps_in_epoch = dataset_size // batch_size
        average_over = steps_in_epoch * int(np.sqrt(batch_size))

        # Compute rolling average of batch sharpness for smoother visualization
        df['effective_step_sharpness_avg'] = (df['effective_step_sharpness']).rolling(window=average_over,
                                                                                      min_periods=1,
                                                                                      center=True).mean()
        ax.plot(df['step'], df['effective_step_sharpness_avg'], color='#2ca02c',
                label='effective step sharpness average', linewidth=1.5)

        if plot_momentum:
            # NEW: Momentum effective step sharpness (rolling average - GREEN)
            df['momentum_step_sharpness_avg'] = (df['momentum_effective_batch_sharpness']).rolling(window=average_over,
                                                                                                   min_periods=1,
                                                                                                   center=True).mean()
            ax.plot(df['step'], df['momentum_step_sharpness_avg'], color='green',
                    label='momentum step sharpness average', linewidth=1.5)

    if plot_batch_sharpness:
        # Plot the averaged batch sharpness
        valid_data_true_batch_sharpness = df[['step', 'true_effective_batch_sharpness']].dropna()
        ax.plot(valid_data_true_batch_sharpness['step'],
                valid_data_true_batch_sharpness['true_effective_batch_sharpness'],
                color='mediumpurple', alpha=0.6, label='effective batch sharpness', linewidth=1.5)

        if plot_momentum:
            # NEW: True momentum effective batch sharpness (line - FOREST GREEN)
            valid_data_true_mom_sharpness = df[['step', 'true_momentum_effective_batch_sharpness']].dropna()
            ax.plot(valid_data_true_mom_sharpness['step'],
                    valid_data_true_mom_sharpness['true_momentum_effective_batch_sharpness'],
                    color='forestgreen', alpha=1, label='momentum effective batch sharpness', linewidth=1.5)

    if plot_batch_sharpness_average:
        # Calculate averaging window based on dataset size and batch size
        dataset_size = 8192
        steps_in_epoch = dataset_size // batch_size
        average_over = steps_in_epoch * int(np.sqrt(batch_size)) * 2

        # Compute rolling average of batch sharpness for smoother visualization
        df['true_effective_batch_sharpness_avg'] = (df['true_effective_batch_sharpness']).rolling(window=average_over,
                                                                                                  min_periods=1,
                                                                                                  center=True).mean()
        ax.plot(df['step'], df['true_effective_batch_sharpness_avg'], color='purple',
                label='effective batch sharpness rolling average',
                linewidth=1.5)

        if plot_momentum:
            # NEW: True momentum effective batch sharpness (rolling average - DARK GREEN)
            df['true_momentum_batch_sharpness_avg'] = (df['true_momentum_effective_batch_sharpness']).rolling(
                window=average_over, min_periods=1,
                center=True).mean()
            ax.plot(df['step'], df['true_momentum_batch_sharpness_avg'], color='darkgreen',
                    label='momentum effective batch sharpness rolling average',
                    linewidth=1.5)

    if plot_lambda_max:
        # Filter out NaN values for clean plotting
        valid_data_effective = df[['step', 'effective_lmax']].dropna()

        # plot effective lmax
        ax.plot(valid_data_effective['step'],
                valid_data_effective['effective_lmax'],
                label=r'effective sharpness',
                color='#1f77b4',
                linewidth=1.5)

    # 1. Extract the handles and labels
    handles, labels = ax.get_legend_handles_labels()

    # 2. Define your exact desired order using dynamic flags
    desired_order = [threshold_label]

    if plot_step_sharpness:
        desired_order.append('effective step sharpness')
        if plot_momentum:
            desired_order.append('momentum effective step sharpness')

    if plot_step_sharpness_average:
        desired_order.append('effective step sharpness average')
        if plot_momentum:
            desired_order.append('momentum step sharpness average')

    if plot_lambda_max:
        desired_order.append('effective sharpness')

    if plot_batch_sharpness:
        desired_order.append('effective batch sharpness')
        if plot_momentum:
            desired_order.append('momentum effective batch sharpness')

    if plot_batch_sharpness_average:
        desired_order.append('effective batch sharpness rolling average')
        if plot_momentum:
            desired_order.append('momentum effective batch sharpness rolling average')

    # 3. Create new lists for the reordered handles and labels
    reordered_handles = []
    reordered_labels = []

    # 4. Safely map them according to your desired_order list
    for item in desired_order:
        if item in labels:
            idx = labels.index(item)
            reordered_handles.append(handles[idx])
            reordered_labels.append(labels[idx])

    # Catch any leftover items that were plotted but not explicitly named in desired_order
    for h, l in zip(handles, labels):
        if l not in reordered_labels:
            reordered_handles.append(h)
            reordered_labels.append(l)

    # 5. Plot the legend with the new order
    ax.legend(reordered_handles, reordered_labels, loc='upper left')
    ax.set_title('Evolution of sharpness values')
    ax.set_xlabel('steps')

    # Save plot to img folder in the same directory as this script
    script_dir = Path(__file__).parent
    img_dir = script_dir / 'img'
    img_dir.mkdir(exist_ok=True)

    # UPDATED: Use path.name instead of most_recent_folder.name
    plot_filename = f"{path.name}_results_effective.png"
    save_path = img_dir / plot_filename

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {save_path}")