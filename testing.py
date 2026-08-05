import torch
import torch.nn as nn
from pathlib import Path
import numpy as np
import argparse

# Import necessary functions from your utility files
from utils.data import prepare_dataset, get_dataset_presets
from utils.nets import get_model_presets, prepare_net
from utils.measure import calculate_accuracy


# ==========================================================================================
# MAIN TESTING SCRIPT
# ==========================================================================================

def main():
    # --- Configuration ---
    # Assumes datasets folder is in the same directory
    DATASET_FOLDER = Path("../datasets")  # Assumes datasets folder is in the same directory
    MODEL_PATH = Path("../results/cifar10_2cls_vit_torch/20250813_2134_32_lr0.00100_b64/checkpoints/net_final.pt")

    # These parameters must match the training script to load the model correctly
    MODEL_NAME = 'vit_torch'
    DATASET_NAME = 'cifar10_2cls'
    CLASSES = [1, 9]  # automobile, truck

    # Parameters for the new test data split
    # The training used the first 4096 images of each class (8192 total)
    TRAINING_SIZE = 8192
    # We will test on the *next* 4096 images (2048 of each class)
    TEST_SPLIT_SIZE = 4096

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- 1. Reconstruct and Load Model ---
    print("Reconstructing model architecture...")
    model_presets = get_model_presets()
    dataset_presets = get_dataset_presets()

    params = model_presets[MODEL_NAME]['params']
    params.update(dataset_presets[DATASET_NAME])

    # Use prepare_net from nets.py
    net = prepare_net(model_type=model_presets[MODEL_NAME]['type'], params=params)

    print(f"Loading model weights from {MODEL_PATH}...")
    if not MODEL_PATH.exists():
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        print("Please make sure 'net_final.pt' is in the same directory as this script.")
        return

    net.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    net.to(device)
    net.eval()  # Set model to evaluation mode

    # --- 2. Prepare the Test Data ---
    print(f"Loading next {TEST_SPLIT_SIZE} images of automobiles and trucks...")
    # The training script used the first 4096 of each, so we start from index 4096.
    try:
        # We can reuse the main `prepare_dataset` function. 
        # Since it doesn't support an offset, we'll manually slice the full dataset it returns.
        X_full, Y_full, _, _ = prepare_dataset(
            dataset=DATASET_NAME,
            dataset_folder=DATASET_FOLDER,
            num_data=10000,  # Load more than enough data to get our slice
            classes=CLASSES
        )

        # Manually select the next slice of data
        offset = TRAINING_SIZE
        X_test = X_full[offset: offset + TEST_SPLIT_SIZE]
        Y_test = Y_full[offset: offset + TEST_SPLIT_SIZE]

        X_test, Y_test = X_test.to(device), Y_test.to(device)
        print(f"Test data loaded successfully. Shape: {X_test.shape}")
    except Exception as e:
        print(
            f"ERROR: Could not load the dataset. Make sure the CIFAR-10 dataset is downloaded in the '{DATASET_FOLDER}/cifar10' directory.")
        print(f"Details: {e}")
        return

    # --- 3. Run Inference and Evaluate ---
    print("Running inference on the new test data...")
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        # Process in batches to avoid memory issues if the test set is large
        batch_size = 32
        all_preds = []
        for i in range(0, len(X_test), batch_size):
            X_batch = X_test[i:i + batch_size]
            outputs = net(X_batch).squeeze()
            all_preds.append(outputs)

        all_preds = torch.cat(all_preds)

        # Use calculate_accuracy from measure.py
        accuracy = calculate_accuracy(all_preds, Y_test)
        correct_predictions = int(accuracy * len(Y_test))
        total_samples = len(Y_test)

    # --- 4. Report Results ---
    print("\n--- Test Results ---")
    print(f"Dataset: CIFAR-10, next {TEST_SPLIT_SIZE} samples of Automobiles vs. Trucks")
    print(f"Correct Predictions: {correct_predictions} / {total_samples}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("--------------------")


if __name__ == '__main__':
    # Create a dummy datasets folder if it doesn't exist, as torchvision needs it.
    Path("./datasets").mkdir(exist_ok=True)
    main()
