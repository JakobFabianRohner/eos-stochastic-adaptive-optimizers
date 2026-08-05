from typing import Union

import torch as T
import torch
import torch.nn as nn
from einops import rearrange, repeat
import numpy as np
from torchvision import datasets
from pathlib import Path
import torch.nn.functional as F




def get_dataset_presets():
    dataset_presets = {
        # REMOVED cifar10_2cls and mnist_2cls
            'cifar10': {
                'input_dim': 3 * 32 * 32,
                'output_dim': 10,  # Default to max classes
                'input_channels': 3,
                'image_size': 32
            },
            'fmnist': {
                'input_dim': 1 * 28 * 28,
                'output_dim': 10,  # Default to max classes
                'input_channels': 1,
                'image_size': 28
            },
            'mnist': {
                'input_dim': 1 * 28 * 28,
                'output_dim': 10,  # Default to max classes
                'input_channels': 1,
                'image_size': 28
            },
            'cifar10_2cls': {
                'input_dim': 3 * 32 * 32,
                'output_dim': 2,  # Default to max classes
                'input_channels': 3,
                'image_size': 32
            },
            'cifar10_ez': {
                'input_dim': 3*32*32,
                'output_dim': 10,
                'input_channels': 3,
                'image_size': 32
            },
            'svhn': {
                'input_dim': 3*32*32,
                'output_dim': 10,
                'input_channels': 3,
                'image_size': 32
            }
        }

    return dataset_presets


#function to prepare all the image datasets
def prepare_vision_dataset(
        dataset_name: str,
        dataset_folder: Path,
        num_data: int,
        classes: list = None,
        dataset_seed: int = 888,
        loss_type: str = 'mse'
):
    """
    A unified function to prepare vision datasets like CIFAR10, MNIST, and FashionMNIST.

    - Handles subsetting for an arbitrary number of classes.
    - If 2 classes are specified, maps labels to -1 and 1.
    - If >2 classes are specified, remaps labels to 0, 1, 2...
    - If no classes are specified, uses the full dataset.
    """
    # 1. Select the correct dataset loader and properties
    if dataset_name == 'cifar10':
        dataset_loader = datasets.CIFAR10
        data_folder_name = 'cifar10'
        norm_mean = [0.4914, 0.4822, 0.4465]
        norm_std = [0.2023, 0.1994, 0.2010]
        num_total_classes = 10
    elif dataset_name == 'fmnist':
        dataset_loader = datasets.FashionMNIST
        data_folder_name = 'fmnist'
        norm_mean = [0.2860]
        norm_std = [0.3530]
        num_total_classes = 10
    elif dataset_name == 'mnist':
        dataset_loader = datasets.MNIST
        data_folder_name = 'mnist'
        norm_mean = [0.1307]
        norm_std = [0.3081]
        num_total_classes = 10
    else:
        raise ValueError(f"Dataset {dataset_name} not supported by this function.")

    datafolder = dataset_folder / data_folder_name
    trainset = dataset_loader(root=datafolder, train=True, download=True)
    testset = dataset_loader(root=datafolder, train=False, download=True)

    # Determine the number of classes to use
    if classes:
        num_classes_to_use = len(classes)
        print(f"Using {num_classes_to_use} specified classes: {classes}")
    else:
        num_classes_to_use = num_total_classes
        print(f"Using all {num_total_classes} classes.")

    for partition in ['train', 'test']:
        partition_set = trainset if partition == 'train' else testset

        # Filter data based on selected classes if specified
        if classes:
            #goes through every label in the dataset and checks if that label is in the classes chosen
            mask = np.isin(partition_set.targets, classes)
            partition_data = partition_set.data[mask]
            partition_target = np.array(partition_set.targets)[mask]
        else:  # Use all data
            partition_data = partition_set.data
            partition_target = np.array(partition_set.targets)

        # Subset training data to num_data
        if partition == 'train' and num_data < len(partition_data):
            rng = np.random.default_rng(dataset_seed)
            if classes:
                # Correctly handle remainders from division
                samples_per_class = num_data // len(classes)
                remainder = num_data % len(classes)

                final_indices = []
                for i, c in enumerate(classes):
                    c_indices = np.where(partition_target == c)[0]

                    num_to_take = samples_per_class
                    # Distribute the remainder samples to the first few classes
                    if i < remainder:
                        num_to_take += 1

                    num_to_take = min(num_to_take, len(c_indices))
                    final_indices.append(rng.choice(c_indices, num_to_take, replace=False))

                idx = np.concatenate(final_indices)
            else:
                idx = rng.choice(len(partition_data), num_data, replace=False)
            partition_data = partition_data[idx]
            partition_target = partition_target[idx]

        # Process Images (X)
        X = T.tensor(partition_data)
        if len(X.shape) == 3:  # Add channel dimension for MNIST/FMNIST
            X = X.unsqueeze(1)

        # Handle CIFAR10 dimension order
        if dataset_name == 'cifar10':
            X = rearrange(X, 'b w h c -> b c w h')

        X = X.float() / 255.0
        X = X - T.tensor(norm_mean).view(1, -1, 1, 1)
        X = X / T.tensor(norm_std).view(1, -1, 1, 1)
        X = X.detach()

        # Process Labels (Y)
        Y_raw = T.tensor(partition_target)

        if classes:
            # Remap original class labels (e.g., 3, 5, 7) to new sequential labels (0, 1, 2)
            class_map = {old_label: new_label for new_label, old_label in enumerate(classes)}
            Y = T.tensor([class_map[int(y)] for y in Y_raw])
        else:
            Y = Y_raw

        if loss_type == 'mse':
            Y = F.one_hot(Y.long(), num_classes=num_classes_to_use).float()
        else:  # 'ce' loss
            Y = Y.long()

        if partition == 'train':
            X_train, Y_train = X, Y
        else:
            X_test, Y_test = X, Y

    return X_train, Y_train, X_test, Y_test

def prepare_cifar10_2cls(dataset_folder: Path, num_data: int, classes: list, dataset_seed: int = 888, loss_type: str = 'mse'):
    datafolder = dataset_folder / 'cifar10'
    trainset = datasets.CIFAR10(root=datafolder, train=True, download=False)
    testset = datasets.CIFAR10(root=datafolder, train=False, download=False)

    CLASS1, CLASS2 = classes

    train_size = num_data

    for partition in ['train', 'test']:
        partition_set = trainset if partition == 'train' else testset
        
        idx1 = [i for i, target in enumerate(partition_set.targets) if target == CLASS1]
        idx2 = [i for i, target in enumerate(partition_set.targets) if target == CLASS2]

        if partition == 'train':
            idx1 = idx1[:train_size // 2]
            idx2 = idx2[:train_size // 2]

        idx = idx1 + idx2
        idx.sort()

        partition_data = partition_set.data[idx]
        partition_target = np.array(partition_set.targets)[idx]
        #partition_target = np.array([-1 if target == CLASS2 else 1 for target in partition_target])

        class_map = {CLASS1: 0, CLASS2: 1}
        Y_raw = T.tensor([class_map[c] for c in partition_target])

        # Process Images (X)
        X = T.tensor(partition_data)
        X = rearrange(X, 'b h w c -> b c h w')  # Ensure shape is (B, C, H, W)
        X = X.float() / 255.0

        # Normalize with standard CIFAR-10 stats
        X = X - T.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        X = X / T.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
        X = X.detach()

        # Process Labels (Y) based on loss_type
        if loss_type == 'mse':
            # One-hot encode for MSE loss
            Y = F.one_hot(Y_raw, num_classes=2).float()
        else:  # For 'ce' (Cross-Entropy) loss
            Y = Y_raw.long()
        # --- END OF REVISIONS ---

        Y = Y.detach()

        if partition == 'train':
            X_train, Y_train = X, Y
        else:
            X_test, Y_test = X, Y

    return X_train, Y_train, X_test, Y_test


def prepare_cifar10(dataset_folder: Path, 
                    num_data: int, 
                    dataset_seed: int = 888,
                    loss_type: str = 'mse'
                    ):
    datafolder = dataset_folder / 'cifar10'
    trainset = datasets.CIFAR10(root=datafolder, train=True, download=False)
    testset = datasets.CIFAR10(root=datafolder, train=False, download=False)

    train_size = num_data

    for partition in ['train', 'test']:
        partition_set = trainset if partition == 'train' else testset
        
        if partition == 'train':
            rng = np.random.default_rng(dataset_seed)
            idx = rng.choice(len(partition_set), train_size, replace=False)

        else:
            idx = list(range(len(partition_set)))

        partition_data = partition_set.data[idx]
        partition_target = np.array(partition_set.targets)[idx]

        X = T.tensor(partition_data)
        Y = T.tensor(partition_target)

        # Normalize the images
        X = X / 255.0
        X = X.float()

        X = X - T.tensor([0.4914, 0.4822, 0.4465])
        X = X / T.tensor([0.2023, 0.1994, 0.2010])

        X = rearrange(X, 'b w h c -> b c w h')

        X = X.detach().float()

        # Now Y
        if loss_type == 'mse':
            Y = F.one_hot(Y, num_classes=10).float()
        else:
            Y = Y.long()


        if partition == 'train':
            X_train = X
            Y_train = Y
        else:
            X_test = X
            Y_test = Y
        
    return X_train, Y_train, X_test, Y_test

def prepare_mnist(dataset_folder: Path,
                            num_data: int,
                            dataset_seed: int = 888,
                            loss_type: str = 'mse'
                            ):
    datafolder = dataset_folder / 'mnist'
    trainset = datasets.MNIST(root=datafolder, train=True, download=True)
    testset = datasets.MNIST(root=datafolder, train=False, download=True)

    train_size = num_data

    for partition in ['train', 'test']:
        partition_set = trainset if partition == 'train' else testset

        if partition == 'train':
            rng = np.random.default_rng(dataset_seed)
            idx = rng.choice(len(partition_set), train_size, replace=False)
        else:
            idx = list(range(len(partition_set)))

        partition_data = partition_set.data[idx]
        partition_target = np.array(partition_set.targets)[idx]

        X = partition_data.unsqueeze(1)  # Add channel dimension
        Y = T.tensor(partition_target)

        # Normalize the images
        X = X / 255.0
        X = X.float()

        # Standard normalization for MNIST
        X = X - 0.1307
        X = X / 0.3081

        X = X.detach().float()

        # Now Y
        if loss_type == 'mse':
            Y = F.one_hot(Y, num_classes=10).float()
        else:
            Y = Y.long()

        if partition == 'train':
            X_train = X
            Y_train = Y
        else:
            X_test = X
            Y_test = Y

    return X_train, Y_train, X_test, Y_test


def prepare_mnist_2cls(dataset_folder: Path, num_data: int, classes: list, dataset_seed: int = 888,
                       loss_type: str = 'mse'):
    datafolder = dataset_folder / 'mnist'
    trainset = datasets.MNIST(root=datafolder, train=True, download=True)
    testset = datasets.MNIST(root=datafolder, train=False, download=True)

    CLASS1, CLASS2 = classes
    train_size = num_data

    for partition in ['train', 'test']:
        partition_set = trainset if partition == 'train' else testset

        idx1 = [i for i, target in enumerate(partition_set.targets) if target == CLASS1]
        idx2 = [i for i, target in enumerate(partition_set.targets) if target == CLASS2]

        if partition == 'train':
            idx1 = idx1[:train_size // 2]
            idx2 = idx2[:train_size // 2]

        idx = idx1 + idx2
        idx.sort()

        partition_data = partition_set.data[idx]
        partition_target = np.array(partition_set.targets)[idx]
        partition_target = np.array([-1 if target == CLASS2 else 1 for target in partition_target])

        X = T.tensor(partition_data).unsqueeze(1)  # Add channel dimension
        Y = T.tensor(partition_target)

        # Normalize the images
        X = X / 255.0
        X = X.float()
        X = X - 0.1307
        X = X / 0.3081
        X = X.detach()

        # Now Y
        Y = Y.float().detach()

        if partition == 'train':
            X_train = X
            Y_train = Y
        else:
            X_test = X
            Y_test = Y

    return X_train, Y_train, X_test, Y_test

def prepare_fmnist(dataset_folder: Path, 
                            num_data: int, 
                            dataset_seed: int = 888,
                            loss_type: str = 'mse'
                            ):
    datafolder = dataset_folder / 'fmnist'
    trainset = datasets.FashionMNIST(root=datafolder, train=True, download=False)
    testset = datasets.FashionMNIST(root=datafolder, train=False, download=False)

    train_size = num_data

    for partition in ['train', 'test']:
        partition_set = trainset if partition == 'train' else testset
        
        if partition == 'train':
            rng = np.random.default_rng(dataset_seed)
            idx = rng.choice(len(partition_set), train_size, replace=False)
        else:
            idx = list(range(len(partition_set)))

        partition_data = partition_set.data[idx]
        partition_target = np.array(partition_set.targets)[idx]

        X = partition_data.unsqueeze(1)  # Add channel dimension
        Y = T.tensor(partition_target)

        # Normalize the images
        X = X / 255.0
        X = X.float()

        # Standard normalization for Fashion-MNIST
        X = X - 0.2860
        X = X / 0.3530

        X = X.detach().float()

        # Now Y
        if loss_type == 'mse':
            Y = F.one_hot(Y, num_classes=10).float()
        else:
            Y = Y.long()

        if partition == 'train':
            X_train = X
            Y_train = Y
        else:
            X_test = X
            Y_test = Y
        
    return X_train, Y_train, X_test, Y_test

def prepare_cifar100(num_data: int):
    pass

def prepare_svhn(dataset_folder: Path, 
                    num_data: int, 
                    dataset_seed: int = 888,
                    loss_type: str = 'mse'
                    ):
    import scipy.io as sio
    
    datafolder = dataset_folder / 'svhn'

    svhn_train_path = datafolder / 'train_32x32.mat'
    svhn_test_path = datafolder / 'test_32x32.mat'

    # Load training data
    train_data = sio.loadmat(svhn_train_path)
    X_svhn_train = np.transpose(train_data['X'], (3, 0, 1, 2))  # Convert to (N, H, W, C)
    Y_svhn_train = train_data['y'].reshape(-1)
    # SVHN labels are from 1-10, with 10 representing 0. Convert to 0-9
    Y_svhn_train[Y_svhn_train == 10] = 0

    # Load test data
    test_data = sio.loadmat(svhn_test_path)
    X_svhn_test = np.transpose(test_data['X'], (3, 0, 1, 2))
    Y_svhn_test = test_data['y'].reshape(-1)
    Y_svhn_test[Y_svhn_test == 10] = 0

    # Convert to torch tensors
    X_svhn_train = torch.from_numpy(X_svhn_train).float() / 255.0  # Normalize to [0, 1]
    Y_svhn_train = torch.from_numpy(Y_svhn_train).long()
    X_svhn_test = torch.from_numpy(X_svhn_test).float() / 255.0
    Y_svhn_test = torch.from_numpy(Y_svhn_test).long()


    for partition in ['train', 'test']:
        if partition == 'train':
            X = X_svhn_train
            Y = Y_svhn_train
            # If num_data is specified, limit the training data
            if num_data > 0 and num_data <= len(X_svhn_train):
                rng = np.random.default_rng(dataset_seed)
                idx = rng.choice(len(X_svhn_train), num_data, replace=False)
                X = X[idx]
                Y = Y[idx]
        else:
            X = X_svhn_test[:10_000]
            Y = Y_svhn_test[:10_000]
        


        # Normalize the images
        X = X # THE IMAGES ARE ALREADY NORMALIZED
        X = X.float()

        # Normalize using precomputed statistics
        X = X - T.tensor([0.4377, 0.4438, 0.4728])
        X = X / T.tensor([0.1980, 0.2010, 0.1970])

        X = rearrange(X, 'b w h c -> b c w h')

        X = X.detach().float()

        # Now Y
        if loss_type == 'mse':
            Y = F.one_hot(Y, num_classes=10).float()
        else:
            Y = Y.long()


        if partition == 'train':
            X_train = X
            Y_train = Y
        else:
            X_test = X
            Y_test = Y
    
    return X_train, Y_train, X_test, Y_test



def prepare_cifar10_ez(dataset_folder: Path, num_data: int, dataset_seed: int = 888, loss_type: str = 'mse'):
    # Define the file paths
    cifar_folder = dataset_folder / 'cifar10_ez'
    train_x_path = cifar_folder / 'X_train_pulled.npy'
    train_y_path = cifar_folder / 'Y_train.npy'
    test_x_path = cifar_folder / 'X_test_pulled.npy'
    test_y_path = cifar_folder / 'Y_test.npy'
    
    # Load the data
    X_train = torch.tensor(np.load(train_x_path)).float()
    Y_train = torch.tensor(np.load(train_y_path))
    X_test = torch.tensor(np.load(test_x_path)).float()
    Y_test = torch.tensor(np.load(test_y_path))
    
    # If num_data is specified, limit the training data
    if num_data > 0 and num_data <= len(X_train):
        rng = np.random.default_rng(dataset_seed)
        idx = rng.choice(len(X_train), num_data, replace=False)
        X_train = X_train[idx]
        Y_train = Y_train[idx]
    
    # Handle Y based on loss_type
    if loss_type == 'mse':
        Y_train = Y_train.float()
        Y_test = Y_test.float()
        #F.one_hot(Y_test.long(), num_classes=10).float()
    else:
        raise NotImplementedError("Cross-entropy loss is not supported for CIFAR-10 EZ dataset YET")
        Y_train = Y_train.long()
        Y_test = Y_test.long()
    
    return X_train, Y_train, X_test, Y_test


def prepare_dataset(dataset: str, dataset_folder: Union[str, Path], num_data: int, classes: list,
                    dataset_seed: int = 888,
                    loss_type: str = 'mse'
                    ):
    dataset_folder = Path(dataset_folder)
    if dataset in ['cifar10', 'fmnist', 'mnist']:
        # The 'classes' argument from argparse will be passed directly.
        return prepare_vision_dataset(dataset, dataset_folder, num_data, classes, dataset_seed, loss_type)
    if dataset == "cifar10_2cls":
        print(classes)
        return prepare_cifar10_2cls(dataset_folder, num_data, classes, dataset_seed, loss_type)
    # Keep your other specific dataset loaders if they don't fit the vision model
    if dataset == 'cifar10_ez':
        return prepare_cifar10_ez(dataset_folder, num_data, dataset_seed=dataset_seed, loss_type=loss_type)
    if dataset == 'svhn':
        return prepare_svhn(dataset_folder, num_data, dataset_seed=dataset_seed, loss_type=loss_type)
    raise ValueError(f"Dataset '{dataset}' is not recognized.")
