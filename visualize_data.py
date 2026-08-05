import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import numpy as np
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from torchvision import datasets
from einops import rearrange


# NOTE: We are no longer importing from utils.data to handle download issues directly.

def denormalize_image(tensor, dataset_name):
    """
    Reverses the normalization process to make images viewable.

    Args:
        tensor (torch.Tensor): The normalized image tensor.
        dataset_name (str): The name of the dataset ('mnist_2cls' or 'cifar10_2cls').

    Returns:
        np.ndarray: A viewable image in HWC format.
    """
    if 'mnist' in dataset_name:
        # MNIST/FMNIST normalization: (X - 0.1307) / 0.3081
        mean = 0.1307
        std = 0.3081
        tensor = tensor * std + mean  # Reverse normalization
        # Convert to numpy, move channel axis to the end for plotting
        numpy_image = tensor.squeeze().cpu().numpy()
    elif 'cifar10' in dataset_name:
        # CIFAR-10 normalization
        mean = torch.tensor([0.4914, 0.4822, 0.4465])
        std = torch.tensor([0.2023, 0.1994, 0.2010])
        # Reverse normalization
        for i in range(3):
            tensor[i] = tensor[i] * std[i] + mean[i]
        # Convert to numpy, move channel axis to the end for plotting
        numpy_image = tensor.permute(1, 2, 0).cpu().numpy()
    else:
        # Default to just squeezing if unknown
        numpy_image = tensor.squeeze().cpu().numpy()

    # Clip values to be between 0 and 1 for proper display
    numpy_image = np.clip(numpy_image, 0, 1)
    return numpy_image


def visualize_dataset(dataset_name, classes):
    """
    Loads a dataset using your functions and displays a sample of images.
    """
    print(f"Loading dataset: {dataset_name} with classes {classes}...")

    # --- Configuration ---
    DATASET_FOLDER = Path("./datasets")
    NUM_DATA = 100  # We only need a few samples to visualize

    # --- Load Data Directly to Ensure Download ---
    try:
        if 'cifar10' in dataset_name:
            full_trainset = datasets.CIFAR10(root=DATASET_FOLDER / 'cifar10', train=True, download=True)
            data = full_trainset.data
            targets = full_trainset.targets
        elif 'mnist' in dataset_name:
            full_trainset = datasets.MNIST(root=DATASET_FOLDER / 'mnist', train=True, download=True)
            data = full_trainset.data
            targets = full_trainset.targets
        else:
            raise ValueError(f"Unsupported dataset for visualization: {dataset_name}")

        CLASS1, CLASS2 = classes

        idx1 = [i for i, target in enumerate(targets) if target == CLASS1][:NUM_DATA // 2]
        idx2 = [i for i, target in enumerate(targets) if target == CLASS2][:NUM_DATA // 2]

        idx = idx1 + idx2
        idx.sort()

        X_raw = data[idx]
        Y_raw = np.array(targets)[idx]
        Y_transformed = np.array([-1 if target == CLASS2 else 1 for target in Y_raw])

        X_train = torch.tensor(X_raw)
        Y_train = torch.tensor(Y_transformed)

        # Apply normalization
        if 'cifar10' in dataset_name:
            X_train = X_train / 255.0
            X_train = X_train.float()
            X_train = X_train - torch.tensor([0.4914, 0.4822, 0.4465])
            X_train = X_train / torch.tensor([0.2023, 0.1994, 0.2010])
            X_train = rearrange(X_train, 'b w h c -> b c w h')
        elif 'mnist' in dataset_name:
            X_train = X_train.unsqueeze(1)  # Add channel dim
            X_train = X_train / 255.0
            X_train = X_train.float()
            X_train = X_train - 0.1307
            X_train = X_train / 0.3081

    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print("Displaying 16 sample images...")

    # --- Plotting ---
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    fig.suptitle(f'Samples from "{dataset_name}" (Classes: {classes[0]} vs {classes[1]})', fontsize=16)

    for i, ax in enumerate(axes.flat):
        if i >= len(X_train):
            break

        img_tensor = X_train[i]
        label = int(Y_train[i].item())

        # De-normalize for viewing
        img_to_show = denormalize_image(img_tensor, dataset_name)

        ax.imshow(img_to_show, cmap='gray' if 'mnist' in dataset_name else None)
        ax.set_title(f"Class Label: {label}")
        ax.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize dataset samples.')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset to visualize (e.g., mnist_2cls, cifar10_2cls)')
    parser.add_argument('--classes', type=int, nargs=2, default=[1, 9], help='The two classes to visualize.')

    args = parser.parse_args()

    # Create datasets folder if it doesn't exist
    Path("./datasets").mkdir(exist_ok=True)

    visualize_dataset(args.dataset, args.classes)
