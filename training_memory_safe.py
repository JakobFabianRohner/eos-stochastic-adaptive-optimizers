import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch as T
import torch
import torch.nn as nn
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import TensorDataset, DataLoader

from einops import rearrange, repeat
from torch import linalg as LA
import numpy as np
from copy import deepcopy
from pathlib import Path
import math
import random
import argparse

import time

from utils.data import prepare_dataset, get_dataset_presets
from utils.measure import compute_lambdamax_batched, compute_effective_lambdamax, get_safe_vt, \
    compute_batch_sharpness_and_effective_batch_sharpness, get_optimizer_preconditioner_Pt, \
    calculate_averaged_grad_H_grad_monte_carlo, compute_effective_lambdamax_lanczos, compute_lambdamax_batched_lanczos
from utils.nets import SquaredLoss, MLP, CNN, prepare_net, initialize_net, prepare_optimizer, get_model_presets
from utils.nets import ResNet
from utils.storage import initialize_folders
from utils.noise import gd_with_noise, GradStorage
from utils.measure import *

from torch.autograd import grad
import json

"""
basic MLP:
python training_memory_safe.py --dataset cifar10 --model mlp --batch 4 --lr 0.01 --steps 100000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --lambdamax --batch-sharpness 

vit for different learning rates:
python training_memory_safe.py --dataset cifar10 --model vit_torch --batch 8 --lr 0.001 --steps 100000  --num_data 8192 --dataset_seed 888 --init_seed 8888 --lambdamax --batch-sharpness 
python training_memory_safe.py --dataset cifar10 --model vit_torch --classes 1 3 --batch 8 --lr 0.001 --steps 100000  --init_scale 0.2 --num_data 8192 --dataset_seed 888 --init_seed 8888 --lambdamax --batch-sharpness
python training_memory_safe.py --dataset cifar10 --model vit_torch --classes 1 3 --batch 32 --lr 0.002 --steps 100000  --init_scale 0.2 --num_data 8192 --dataset_seed 500 --init_seed 5000 --lambdamax --batch-sharpness
python training_memory_safe.py --dataset cifar10 --model vit --batch 8 --lr 0.05 --steps 50000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --lambdamax --batch-sharpness --amp
python training_memory_safe.py --dataset cifar10_2cls --model vit_torch --batch 8 --lr 0.01 --steps 50000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --lambdamax --batch-sharpness --gradient_clipping 100 --amp
python training_memory_safe.py --dataset mnist_2cls --classes 0 1 --model vit_torch --batch 8 --lr 0.001 --steps 150000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --lambdamax --batch-sharpness --amp
python training_memory_safe.py --dataset fmnist --model vit_torch --batch 8192 --lr 0.002 --steps 1000  --num_data 8192 --init_scale 0.2 --lambdamax --amp
python training_memory_safe.py --dataset mnist --classes 0 1 2 --model vit_torch --batch 8192 --lr 0.002 --steps 1000  --num_data 8192 --init_scale 0.2 --lambdamax --batch-sharpness

Fullbatch RMSProp MLP:
python training_memory_safe.py --dataset cifar10 --classes 0 1 2 3 --model mlp --rmsprop --rmsprop_epsilon 1e-4 --warm_start 10 --batch 8192 --lr 0.0005 --steps 10000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --init_scale 0.3 --lambdamax

batched scalar RMSProp MLP
python training_memory_safe.py --dataset cifar10 --classes 0 1 2 3 --model mlp --scalar_rmsprop --rmsprop_epsilon 1e-7 --warm_start 3 --batch 16 --lr 0.005 --steps 200000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --init_scale 0.7 --lambdamax --batch-sharpness --batch-sharpness-expectation

Fullbatch Adam MLP:
python training_memory_safe.py --dataset cifar10 --classes 0 1 2 3  --model mlp --adam --warm_start 3 --batch 8192 --lr 0.001 --steps 10000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --lambdamax

Batched Adam MLP:
python training_memory_safe.py --dataset cifar10 --classes 0 1 2 3  --model mlp --adam --bias_correction --rmsprop_epsilon 0.0001 --warm_start 3 --batch 1024 --lr 0.0005 --steps 50000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --lambdamax --batch-sharpness --batch-sharpness-expectation


batched adam resnet:
python training_memory_safe.py --dataset cifar10 --classes 0 1 2 3  --model resnet --adam --bias_correction --warm_start 3 --batch 64 --lr 0.0005 --steps 50000  --num_data 8192 --dataset_seed 111 --init_seed 8312 --lambdamax --batch-sharpness --batch-sharpness-expectation



"""

"""
if 'DATASETS' not in os.environ:
    raise ValueError("Please set the environment variable 'DATASETS'. Use 'export DATASETS=/path/to/datasets'")
if 'RESULTS' not in os.environ:
    raise ValueError("Please set the environment variable 'RESULTS'. Use 'export RESULTS=/path/to/results'")

DATASET_FOLDER = Path(os.environ.get('DATASETS'))
RES_FOLDER = Path(os.environ.get('RESULTS'))
"""
DATASET_FOLDER = Path(r"D:\masterarbeit\datasets")
RES_FOLDER = Path(r"D:\masterarbeit\results")


### ALL THE CONDITIIONS WHEN TO CALCULATE SHARPNESS ETC


def calculate_full_ghg_condition(i, step_number, batch_size, initial_sharpness=0, sharpness_every=None):
    if batch_size > 32:
        how_often = 256
    else:
        how_often = 512

    if step_number > 10000:
        how_often = how_often * 2

    return step_number % how_often == 0


def calculate_batch_ghg_condition(i, step_number, batch_size, initial_sharpness=0, sharpness_every=None):
    return step_number % 8 == 0


def calculate_fisher_total_condition(i, step_number, batch_size, initial_sharpness=0, sharpness_every=256):
    if batch_size > 32:
        how_often = 64 * 2
    else:
        how_often = 128 * 2

    if step_number > 10000:
        how_often = how_often * 2

    if step_number > 20000:
        how_often = how_often * 2

    return step_number % how_often == 0


def calculate_fisher_batch_condition(i, step_number, batch_size, initial_sharpness=0, sharpness_every=256):
    if batch_size > 32:
        how_often = 8
    else:
        how_often = 4

    if step_number > 10000:
        how_often = how_often * 2

    return step_number % how_often == 0


##### THE ACTUAL TRAINING

def train(
        net,
        optimizer,
        data,  # tuple of X_train, Y_train, X_test, Y_test
        max_epochs,
        max_steps,
        batch_size,
        save_to,  # folder
        device,
        physical_batch_size,
        lmax_max_size,
        gni_max_size,
        verbose=True,
        loss_fn=nn.MSELoss(),
        permute=True,
        stop_loss=None,
        initial_sharpness=0,
        epoch_to_start=0,
        step_to_start=0,
        sharpness_every=None,
        gd_noise=False,
        noise_magnitude=None,
        results_rarely: bool = False,
        measurements: set = {},
        param_reference=None,  # reference weights to measure distance from during training
        gradient_clipping=None,  # max norm for gradient clipping
        use_amp: bool = False,
        warm_start = False
):
    start_time = time.time()
    print(f"Training started at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

    # --- AMP Setup ---
    use_amp = use_amp and (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    if use_amp:
        print("Using Automatic Mixed Precision (AMP).")

    use_grad_accumulation = ('vit' in args.model) and (batch_size > physical_batch_size)  # and (lmax_max_size > 2048)
    physical_batch_size_lmax = 1024

    effective_v0 = None
    effective_batch_v0 = None

    NET_SAVES_PER_TRAINING = 200

    assert max_epochs is not None or max_steps is not None
    if max_epochs is None:
        max_epochs = 1000000

    X_train, Y_train, X_test, Y_test = data
    X, Y = X_train, Y_train

    net = net.to(device)
    net.train()
    net.float()

    RECORD_EVERY = 20

    save_to.mkdir(parents=True, exist_ok=True)

    model_save_path = save_to / 'checkpoints'
    model_save_path.mkdir(parents=True, exist_ok=True)  # Ensure checkpoints dir exists

    results_file = save_to / 'results.txt'
    if device.type == 'cpu':
        print("Using CPU.")
        results_file = open(results_file, 'a', buffering=1)
        torch.set_num_threads(40)
    else:
        results_file = open(results_file, 'a', buffering=1_00)

    final_file = save_to / 'final.json'
    final_file = open(final_file, 'w')

    X = X.to(device)
    Y = Y.to(device)

    step_number = -1 if step_to_start == 0 else step_to_start

    if gd_noise is not None:
        grad_storage = GradStorage(net, recalculate_every=10)

    steps_in_epoch = len(X) // batch_size if batch_size > 0 else 0
    epochs_expected = max_steps // steps_in_epoch if steps_in_epoch > 0 else 1
    save_net_every = max(epochs_expected // NET_SAVES_PER_TRAINING, 1)

    epoch_loss = float('+inf')
    stop_training = False

    if warm_start > 0:
        if epoch_to_start > 0 or step_to_start > 0:
            print("Skipping warm start because a checkpoint file is provided.")
        else:
            print(f"Warm starting for {warm_start} steps with random batches...")

            for _ in range(warm_start):
                # 1. Sample a random set of indices for a memory-safe physical batch
                shuffle_idx = torch.randperm(len(X))[:batch_size]
                X_warm = X[shuffle_idx]
                Y_warm = Y[shuffle_idx]

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                    preds = net(X_warm).squeeze(dim=-1)
                    loss = loss_fn(preds, Y_warm)

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            step_number = warm_start - 1
            print(f"Warm start complete. Moving to main training loop at step {warm_start}.")

    for epoch in range(epoch_to_start, max_epochs):
        if step_number >= max_steps:
            print(f"Reached max steps {max_steps}, stopping the training")
            results_file.flush()
            results_file.close()
            break

        shuffle = T.randperm(len(X))
        if permute:
            X_shuffled = X[shuffle]
            Y_shuffled = Y[shuffle]
        else:
            X_shuffled = X
            Y_shuffled = Y

        model_save_file = model_save_path / f'net_{epoch}.pt'
        if save_net_every == 0 or epoch % save_net_every == 0:
            T.save(net.state_dict(), model_save_file)

        losses_in_epoch = []
        if stop_training:
            break

        for i in range(0, len(X) // batch_size):
            if step_number >= max_steps: break
            step_number += 1

            # --- PROFILING START ---
            iter_start_time = time.time()

            msg = f"{epoch:03d}, {step_number:05d}, "
            X_batch = X_shuffled[i * batch_size: (i + 1) * batch_size]
            Y_batch = Y_shuffled[i * batch_size: (i + 1) * batch_size]

            # --- 1. TIME THE MEASUREMENT BLOCKS ---
            measure_start_time = time.time()
            # =================== MEASUREMENT BLOCKS ===================
            # Initialize all metrics to NaN
            lmax, full_loss, full_gHg, full_accuracy = np.nan, np.nan, np.nan, np.nan
            batch_lmax, batch_sharpness, batch_sharpness_static = np.nan, np.nan, np.nan
            fisher_total_eigenval, fisher_batch_eigenval = np.nan, np.nan
            gni, param_distance = np.nan, np.nan
            eff_lmax, eff_batch_sharpness_mom, eff_batch_sharpness = np.nan, np.nan, np.nan
            v_t_for_saving, sq_grad_norm = np.nan, np.nan
            batch_sharpness_expectation, eff_batch_sharpness_expectation_mom, eff_batch_sharpness_expectation = np.nan, np.nan, np.nan

            ### LAMBDA MAX WORK ###
            lmax_now_schedule = False
            if 'lmax' in measurements:
                # use same do_lmax for performance
                def do_lmax():
                    how_often = 64 if batch_size <= 32 else 64
                    #if step_number > 10000: how_often *= 2
                    #if step_number > 100_00: how_often *= 2
                    return step_number % how_often == 0

                lmax_now_schedule = do_lmax()

            if lmax_now_schedule:
                lmax_start_time = time.time()


                if len(X) > lmax_max_size:
                    subset_indices = np.random.choice(len(X), lmax_max_size, replace=False)
                    X_subset, Y_subset = X[subset_indices], Y[subset_indices]
                else:
                    X_subset, Y_subset = X, Y

                # for the ViT from pytroch there are optimizations that are fast but you cant caluclate 2nd derivative
                # Use the context manager to switch to the "math" kernel, which supports
                # the second derivatives needed for the Hessian calculation.
                with sdpa_kernel(SDPBackend.MATH):
                    lmax = compute_lambdamax_batched_lanczos(
                        net=net,
                        loss_fn=loss_fn,
                        data_subset=(X_subset, Y_subset),
                        physical_batch_size=physical_batch_size_lmax,
                        max_iterations=100,
                        epsilon=1e-4
                    )
                    if type(optimizer).__name__ in ['SpecialInitRMSprop', 'SpecialInitAdam', 'Adam']:
                        eff_lmax, v_0 = compute_effective_lambdamax_lanczos(
                            network=net,
                            loss_fn=loss_fn,
                            data_subset=(X_subset, Y_subset),
                            optimizer=optimizer,
                            physical_batch_size=physical_batch_size_lmax,
                            v0=effective_v0,
                        )
                        v_t_for_saving = v_0

                # Use smaller physical batches for evaluation if model is too large
                if use_grad_accumulation:
                    eval_dataset = TensorDataset(X_subset, Y_subset)
                    eval_loader = DataLoader(eval_dataset, batch_size=physical_batch_size)
                    total_loss_eval, total_correct_eval = 0.0, 0
                    net.eval()
                    with torch.no_grad():
                        all_preds_eval = []
                        for X_eval, Y_eval in eval_loader:
                            preds_eval = net(X_eval).squeeze(dim=-1)
                            all_preds_eval.append(preds_eval)
                            total_loss_eval += loss_fn(preds_eval, Y_eval).item() * len(X_eval)
                    full_loss = total_loss_eval / len(X_subset)
                    net.train()
                else:  # Fast path for smaller models
                    preds = net(X_subset).squeeze(dim=-1)
                    loss = loss_fn(preds, Y_subset)
                    full_loss = loss.item()
                epoch_loss = full_loss


                if type(optimizer).__name__ == 'ScalarRMSprop':
                    group = optimizer.param_groups[0]
                    current_lr = group['lr']
                    eps = group.get('eps', 1e-7)  # Fetch the epsilon value

                    # nets.py already calculates and stores the corrected 'v' if bias_correction is True
                    if group.get('bias_correction', False):
                        v_t = group.get('v_corrected', 1.0)  # Default to 1.0 to avoid div-by-zero on step 0
                    else:
                        v_t = group.get('v', 1.0)

                    # Since v_t is a PyTorch tensor in your implementation, extract the float
                    # if you are going to use it with numpy
                    if isinstance(v_t, torch.Tensor):
                        v_t = v_t.item()

                    # Access the value we just added to the optimizer class
                    raw_sq_grad_norm = group.get('grad_norm_sq', 0.0)
                    if isinstance(raw_sq_grad_norm, torch.Tensor):
                        raw_sq_grad_norm = raw_sq_grad_norm.item()

                    eff_lmax = lmax / (np.sqrt(v_t) + eps)
                    v_t_for_saving = v_t
                    sq_grad_norm = raw_sq_grad_norm

                if type(optimizer).__name__ in ['ScalarRMSProp', 'SpecialInitRMSprop', 'SpecialInitAdam', 'Adam']:
                    print(f"Epoch {epoch + 1}, epochstep {i}, Total step {step_number}/{max_steps}, time running: {(time.time() - start_time):.2f}. Total lambda max = {lmax:.2f}, eff lambda max = {eff_lmax:.2f}, Loss = {full_loss:.4f}")
                else:
                    print(f"Epoch {epoch + 1}, epochstep {i}, Total step {step_number}/{max_steps}, time running: {(time.time() - start_time):.2f}. Total lambda max = {lmax:.2f}, Loss = {full_loss:.4f}")


                del X_subset, Y_subset


                if math.isnan(full_loss):
                    print("Full loss is NaN, stopping training")
                    stop_training = True
                lmax_time = time.time() - lmax_start_time
                print(f"lmax calculation took {lmax_time:.2f} seconds")
            if stop_loss is not None and epoch_loss < stop_loss:
                print(f"Loss {epoch_loss} is below stop loss {stop_loss}, stopping training")
                stop_training = True


            ### BATCH LAMBDA MAX WORK ###
            batch_lmax_now_schedule = False
            if 'batch_lmax' in measurements:
                how_often = 16
                if step_number > 50_000: how_often = 32
                if step_number > 100_000: how_often = 64
                batch_lmax_now_schedule = step_number % how_often == 0

            if batch_lmax_now_schedule:
                optimizer.zero_grad()

                with sdpa_kernel(SDPBackend.MATH):
                    preds = net(X_batch).squeeze(dim=-1)
                    loss = loss_fn(preds, Y_batch)
                    batch_lmax = compute_lambdamax(loss, net, max_iterations=50, epsilon=1e-3).item()

                del preds, loss



            ### BATCH SHARPNESS WORK ###
            batch_sharpness_now_schedule = False
            if 'batch_sharpness' in measurements:
                how_often = 8
                batch_sharpness_now_schedule = step_number % how_often == 0

            if batch_sharpness_now_schedule:
                batch_sharpness_start_time = time.time()

                optimizer.zero_grad()
                with sdpa_kernel(SDPBackend.MATH):
                    preds = net(X_batch).squeeze(dim=-1)
                    loss = loss_fn(preds, Y_batch)

                    if type(optimizer).__name__ in ['SpecialInitRMSprop', 'SpecialInitAdam', 'Adam']:
                        # Fetch the exact P_t vector dynamically
                        P_t_vector, first_v_val = get_optimizer_preconditioner_Pt(optimizer)
                        P_t_vector = P_t_vector.to(device)

                        # Calculate both in one shot!
                        batch_sharpness, eff_batch_sharpness, eff_batch_sharpness_mom, sq_grad_norm = compute_batch_sharpness_and_effective_batch_sharpness(
                            loss=loss,
                            optimizer=optimizer,
                            P_t_vector=P_t_vector
                        )

                        v_t_for_saving = first_v_val
                    else:
                        # Fallback to just normal sharpness if not using an adaptive optimizer
                        batch_sharpness = compute_grad_H_grad(loss, net).item()

                del preds, loss
                batch_sharpness_time = time.time() - batch_sharpness_start_time
                #print(f"batch sharpness calulcation took {batch_sharpness_time:.2f} seconds")

                if type(optimizer).__name__ == 'ScalarRMSprop':
                    group = optimizer.param_groups[0]
                    current_lr = group['lr']
                    eps = group.get('eps', 1e-8)

                    # Fetch from group, just like the lmax block does
                    if group.get('bias_correction', False):
                        v_t = group.get('v_corrected', 0.0)
                    else:
                        v_t = group.get('v', 0.0)

                    if isinstance(v_t, torch.Tensor):
                        v_t = v_t.item()

                    # Extract the value we added to the ScalarRMSprop class
                    raw_sq_grad_norm = group.get('grad_norm_sq', 0.0)

                    # Ensure it's a float for saving/logging
                    if isinstance(raw_sq_grad_norm, torch.Tensor):
                        sq_grad_norm = raw_sq_grad_norm.item()
                    else:
                        sq_grad_norm = raw_sq_grad_norm

                    # Using the exact formula you requested
                    eff_batch_sharpness =  batch_sharpness / (np.sqrt(v_t) + 1e-7)
                    v_t_for_saving = v_t

                    # Save the norm of the squared gradient here
                    sq_grad_norm = sq_grad_norm

            ### BATCH SHARPNESS EXPECTATION WORK ###
            batch_sharpness_expectation_now_schedule = False
            if 'batch_sharpness_expectation' in measurements:
                how_often = 128 if batch_size < 32 else 128
                #if step_number > 5000: how_often *= 2
                if step_number > 50000: how_often *= 4
                batch_sharpness_expectation_now_schedule = step_number % how_often == 16

            if batch_sharpness_expectation_now_schedule:
                batch_sharpness_exp_start_time = time.time()

                with sdpa_kernel(SDPBackend.MATH):

                    if type(optimizer).__name__ in ['SpecialInitRMSprop', 'SpecialInitAdam', 'Adam']:
                        # Fetch preconditioner for Adam/RMSprop, it is actually P_{t-1} which we want
                        P_t_vector, _ = get_optimizer_preconditioner_Pt(optimizer)
                        P_t_vector = P_t_vector.to(device)

                        batch_sharpness_expectation, eff_batch_sharpness_expectation, eff_batch_sharpness_expectation_mom = calculate_averaged_grad_H_grad_monte_carlo(
                            net=net, X=X, Y=Y, loss_fn=loss_fn, batch_size=batch_size,
                            optimizer=optimizer, P_t_vector=P_t_vector,
                            n_estimates=50, min_estimates=10, eps=0.005
                        )
                    else:
                        # Fallback for SGD and ScalarRMSprop
                        batch_sharpness_expectation, _, _ = calculate_averaged_grad_H_grad_monte_carlo(
                            net=net, X=X, Y=Y, loss_fn=loss_fn, batch_size=batch_size,
                            n_estimates=50, min_estimates=10, eps=0.005
                        )
                        eff_batch_sharpness_expectation = np.nan

                        # Handle specific scalar math for ScalarRMSprop
                        if type(optimizer).__name__ == 'ScalarRMSprop':
                            group = optimizer.param_groups[0]
                            if group.get('bias_correction', False):
                                v_t_exp = group.get('v_corrected', 0.0)
                            else:
                                v_t_exp = group.get('v', 0.0)

                            if isinstance(v_t_exp, torch.Tensor):
                                v_t_exp = v_t_exp.item()

                            eff_batch_sharpness_expectation = batch_sharpness_expectation / (np.sqrt(v_t_exp) + 1e-7)

                exp_time = time.time() - batch_sharpness_exp_start_time
                print(f"Expectation took {exp_time:.2f}s, batch sharpness: {batch_sharpness_expectation:.2f}s, effective batch sharpness: {eff_batch_sharpness_expectation:.2f}s")

            ### STATIC BATCH SHARPNESS WORK ###
            batch_sharpness_static_now = False
            if 'batch_sharpness_static' in measurements:
                how_often = 128 if batch_size < 32 else 64
                if step_number > 5000: how_often *= 2
                if step_number > 50000: how_often *= 2
                batch_sharpness_static_now = step_number % how_often == 0

            if batch_sharpness_static_now:
                with sdpa_kernel(SDPBackend.MATH):
                    batch_sharpness_static = calculate_averaged_grad_H_grad(net, X, Y, loss_fn, batch_size=batch_size,
                                                                            n_estimates=600, tolerance=0.01)

            ### FISHER WORK ###
            if 'fisher' in measurements:
                if calculate_fisher_total_condition(i, step_number, batch_size, initial_sharpness, sharpness_every):
                    fisher_total_eigenval = compute_fisher_eigenvalues(net, X).item()
                if calculate_fisher_batch_condition(i, step_number, batch_size, initial_sharpness, sharpness_every):
                    fisher_batch_eigenval = compute_fisher_eigenvalues(net, X_batch).item()

            ### GNI WORK ###
            gni_now = False
            if 'gni' in measurements:
                how_often = 256 if batch_size < 32 else 64
                # if step_number > 5000: pass
                gni_now = step_number % how_often == 0
                if step_number - step_to_start < 8: gni_now = True

            if gni_now:
                if len(X) > gni_max_size:
                    subset_indices = np.random.choice(len(X), gni_max_size, replace=False)
                    X_subset, Y_subset = X[subset_indices], Y[subset_indices]
                else:
                    X_subset, Y_subset = X, Y
                with sdpa_kernel(SDPBackend.MATH):
                    gni = calculate_averaged_gni(net=net, X=X_subset, Y=Y_subset, loss_fn=loss_fn,
                                                 batch_size=batch_size, n_estimates=500, tolerance=0.01)
                print(f"Epoch {epoch + 1} Step {i} GNI = {gni:.2f}".format(epoch + 1, step_number, gni))

            ### WEIGHT DISTANCE WORK ###
            if 'param_distance' in measurements:
                if param_reference is None: raise ValueError("Provide reference weights for param_distance")
                param_distance = calculate_param_distance(net, param_reference).item()

            ### FULL LOSS FOR GNI ###
            """
            full_loss_now = False
            if 'gni' in measurements:
                if step_number - step_to_start < 32: full_loss_now = True
                if step_number % 32 == 0: full_loss_now = True
            """
            # change to only calculate full_loss if we calculated gni, also only use 512 datapoints for full loss
            full_loss_now = gni_now
            if full_loss_now and not lmax_now_schedule:  # Avoid re-calculating if lmax block already did
                preds = net(X_subset).squeeze(dim=-1)
                loss = loss_fn(preds, Y_subset)
                full_loss = loss.item()
                del preds, loss
                del X_subset, Y_subset

            ######## SGD STEP #######

            if stop_training: break
            optimizer.zero_grad(set_to_none=True)

            sgd_start_time = time.time()

            if not gd_noise:

                if use_grad_accumulation:
                    accumulated_loss = 0.0
                    num_accumulation_steps = math.ceil(len(X_batch) / physical_batch_size)

                    for k in range(0, len(X_batch), physical_batch_size):
                        X_phys_batch = X_batch[k: k + physical_batch_size]
                        Y_phys_batch = Y_batch[k: k + physical_batch_size]

                        with torch.amp.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                            preds = net(X_phys_batch).squeeze(dim=-1)
                            loss = loss_fn(preds, Y_phys_batch)

                        if math.isinf(loss.item()) or math.isnan(loss.item()):
                            print(
                                f"WARNING: Step {step_number}, physical batch {k // physical_batch_size}: Loss is {loss.item()}, skipping backward pass.")
                            continue

                        accumulated_loss += loss.item() * len(X_phys_batch)
                        scaled_loss = loss / num_accumulation_steps
                        scaler.scale(scaled_loss).backward()

                    batch_loss = accumulated_loss / len(X_batch) if len(X_batch) > 0 else 0.0

                else:  # Fast path for smaller models or small batches
                    with torch.amp.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                        preds = net(X_batch).squeeze(dim=-1)
                        loss = loss_fn(preds, Y_batch)
                    batch_loss = loss.item()
                    if not (math.isinf(batch_loss) or math.isnan(batch_loss)):
                        scaler.scale(loss).backward()

                if not (math.isinf(batch_loss) or math.isnan(batch_loss)):
                    if use_amp:
                        scaler.unscale_(optimizer)  # Unscale before clipping

                    if gradient_clipping is not None:
                        unclipped_grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(),
                                                                             max_norm=gradient_clipping)
                        if unclipped_grad_norm.item() > gradient_clipping:
                            print(
                                f"WARNING: Step {step_number}: Grad norm {unclipped_grad_norm:.2f} > {gradient_clipping}. Clipped.")

                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()

                else:
                    print(f"WARNING: Step {step_number}: Loss is {batch_loss}, skipping optimizer step.")

            else:
                loss = gd_with_noise(net=net, X=X, Y=Y, loss_fn=loss_fn, noise_type=gd_noise,
                                     optimizer=optimizer, batch_size=batch_size, step_number=step_number,
                                     grad_storage=grad_storage, noise_magnitude=noise_magnitude)
                batch_loss = loss.item()
            #sgd_step_time = time.time() - sgd_start_time
            #if step_number % 8 == 0:
            #    print(f"SGD step took {sgd_step_time:.2f} seconds.")
            losses_in_epoch.append(batch_loss)

            ############## RECORD THE RESULTS ##############
            msg += f"{batch_loss:7.6f},{full_loss:7.6f},{batch_lmax:6.2f},{lmax:6.2f},{batch_sharpness:6.1f},{full_gHg:6.1f},{fisher_batch_eigenval:6.2f},{fisher_total_eigenval:6.1f},{batch_sharpness_static:6.2f},{gni:6.2f},{full_accuracy:6.2f},{param_distance:.7e},{eff_lmax:6.2f},{eff_batch_sharpness:6.2f},{v_t_for_saving:6.6f},{sq_grad_norm:6.2f},{batch_sharpness_expectation:6.2f},{eff_batch_sharpness_expectation:6.2f}, {eff_batch_sharpness_mom:6.2f}, {eff_batch_sharpness_expectation_mom:6.2f}"
            results_file.write(msg + "\n")

        if stop_training: break
        epoch_loss = np.mean(losses_in_epoch) if losses_in_epoch else float('inf')
        results_file.flush()

    T.save(net.state_dict(), model_save_path / f'net_final.pt')
    results_file.close()
    end_time = time.time()
    print(f"Training finished at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print(f"Total training time: {end_time - start_time:.2f} seconds")

    ### FINAL MEASUREMENT BLOCK ###
    if 'final' in measurements:
        print("Starting final measurements...")
        final_sharpness = {}
        STEPS_TO_DO = 1000
        batch_sharpnesses = []

        for i in range(STEPS_TO_DO):
            # Define the large logical batch for this step
            shuffle = T.randperm(len(X))
            X_logical_batch = X[shuffle][:batch_size]
            Y_logical_batch = Y[shuffle][:batch_size]

            # --- 1. Safely calculate batch sharpness ---
            # We do this on a smaller, representative batch that is guaranteed to fit in memory.
            if i % 10 == 0:  # Sample sharpness periodically
                with sdpa_kernel(SDPBackend.MATH):
                    # Take a physical-sized chunk from the logical batch for the measurement
                    X_measure_batch = X_logical_batch[:physical_batch_size]
                    Y_measure_batch = Y_logical_batch[:physical_batch_size]

                    preds = net(X_measure_batch).squeeze(dim=-1)
                    loss = loss_fn(preds, Y_measure_batch)
                    batch_sharpness = compute_grad_H_grad(loss, net).item()
                    batch_sharpnesses.append(batch_sharpness)

            # --- 2. Safely perform optimizer step with gradient accumulation ---
            optimizer.zero_grad()

            # For large models, accumulate gradients over smaller physical batches
            if use_grad_accumulation:
                for k in range(0, len(X_logical_batch), physical_batch_size):
                    X_phys_batch = X_logical_batch[k: k + physical_batch_size]
                    Y_phys_batch = Y_logical_batch[k: k + physical_batch_size]

                    preds = net(X_phys_batch).squeeze(dim=-1)
                    # Scale loss to average the gradient over the full logical batch
                    loss = loss_fn(preds, Y_phys_batch) * (len(X_phys_batch) / len(X_logical_batch))
                    loss.backward()
            else:  # Fast path for small models / small batches
                preds = net(X_logical_batch).squeeze(dim=-1)
                loss = loss_fn(preds, Y_logical_batch)
                loss.backward()

            optimizer.step()

        final_sharpness['batch_sharpness'] = batch_sharpnesses
        json.dump(final_sharpness, final_file, indent=4)

        with sdpa_kernel(SDPBackend.MATH):
            fullbs = compute_lambdamax_batched(
                net=net,
                loss_fn=loss_fn,
                data_subset=(X, Y),
                physical_batch_size=physical_batch_size,
                max_iterations=1000,
                epsilon=1e-4
            )

        final_sharpness['lambda_max'] = fullbs
        if type(optimizer).__name__ == 'ScalarRMSprop':
            final_sharpness['effective_lambda_max'] =  fullbs / np.sqrt(v_t)
            current_lr = optimizer.param_groups[0]['lr']
            v_t = optimizer.state.get('v', 0.0)
            final_sharpness['effective_batch_sharpness'] = [bs * math.sqrt(v_t) for bs in
                                                            batch_sharpnesses]

        final_file.seek(0)
        json.dump(final_sharpness, final_file, indent=4)

    final_file.close()


if __name__ == '__main__':
    seed = 888
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Command line arguments
    parser = argparse.ArgumentParser(description='Training script')
    # Training parameters
    parser.add_argument('--batch', type=int, default=64, help='Input batch size for training')
    parser.add_argument('--epochs', type=int, help='Number of epochs to train')
    parser.add_argument('--steps', type=int, default=10000,
                        help='Number of steps to train. Either epochs or steps should be provided')
    parser.add_argument('--warm_start', type=int, default=0,
                        help='Number of preliminary steps to prime the optimizer state')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate for training')
    parser.add_argument('--stop_loss', type=float, default=None, help='Stop training if loss goes below this value')
    parser.add_argument('--gradient-clipping', type=float, default=None,
                        help='Max norm for gradient clipping. Default: None')
    parser.add_argument('--amp', action='store_true', help='If set, use Automatic Mixed Precision (AMP) for training.')

    # Loss function
    parser.add_argument('--loss', type=str, default='mse', choices=['mse', 'ce'],
                        help='Loss function to use (mse or ce)')

    # Dataset configuration
    parser.add_argument('--dataset', type=str, default='cifar10', help='Dataset to use for training')
    # parser.add_argument('--classes', type=int, nargs=2, default=[1, 9], help='Two class labels to use for training. Default is [1, 9], as being probably the most difficult classes to separate')
    parser.add_argument('--classes', type=int, nargs='+', default=None,
                        help='A list of class labels to use for training. If not provided, all classes are used.')
    parser.add_argument('--num_data', type=int, default=1024, help='Number of datapoints to train on')

    # Model configuration
    parser.add_argument('--model', type=str, default='mlp', help='Network architecture to use for training')
    parser.add_argument('--init_scale', type=float, default=None, help='Initialization scale for network weights')
    parser.add_argument('--no_init', action='store_true', help='If set, do not initialize network weights')

    # Continuation options
    parser.add_argument('--cont_folder', type=str, default=None, help='Folder to continue training from')
    parser.add_argument('--cont_epoch', type=int, default=0, help='Epoch to continue training from')
    parser.add_argument('--cont_last', action='store_true',
                        help='If set, continue training from the last run that fits the parameters')

    # Momentum and adam
    parser.add_argument('--momentum', type=float, default=None, help='Momentum for SGD optimizer')
    parser.add_argument('--adam', action='store_true', help='If set, use Adam optimizer instead of SGD')
    #Scalar RMS Prop
    parser.add_argument('--scalar_rmsprop', action='store_true', help='If set, use Scalar RMSprop optimizer')
    parser.add_argument('--rmsprop', action='store_true', help='If set, use standard PyTorch RMSprop optimizer')
    parser.add_argument('--rmsprop_alpha', type=float, default=0.99, help='Smoothing constant for Scalar RMSprop')
    parser.add_argument('--bias_correction', action='store_true',
                        help='Enable bias correction for custom optimizers')
    parser.add_argument('--rmsprop_epsilon', type=float, default=1e-7,
                        help='Term added to the denominator to improve numerical stability for RMSprop')

    # Measurement settings
    parser.add_argument('--sharp_every', type=int, help='Frequency of sharpness computation')
    parser.add_argument('--init_sharp', type=int, default=0, help='Compute total sharpness for the first n steps')

    parser.add_argument('--physical_batch_size', type=int, default=4092,
                        help='Batch size for memory-intensive computations like Hessian-vector products.')
    parser.add_argument('--lmax_max_size', type=int, default=2048,
                        help='Maximum number of samples to use for full lambda_max calculation.')
    parser.add_argument('--gni_max_size', type=int, default=2048,
                        help='Maximum number of samples to use for GNI calculation.')

    # Measurement settings (main)
    # parser.add_argument('--fullbs', action='store_true', help='If set, compute the lambda_max, aka FullBS')
    parser.add_argument('--lambdamax', '--lmax', action='store_true', help='If set, compute the lambda_max, aka FullBS')
    parser.add_argument('--batch-sharpness', '--bs', action='store_true',
                        help='If set, compute the batch sharpness in one step (aka not averaged, aka gradient-Hessian-gradient without the expectation). Average over multiple steps (and thus batches to get the batch sharpness). Compare with batch-sharpness-static, where the average is done over multiple batches within one step.')
    parser.add_argument('--batch-sharpness-expectation', action='store_true',
                        help='If set, compute the expected batch sharpness (which is the real batch sharpness that uses expectation) via Monte Carlo sampling')
    parser.add_argument('--batch-lambdamax', '--batchlmax', action='store_true',
                        help='If set, compute the batch lambda_max(H_B), aka batch lambda max')
    parser.add_argument('--batch-sharpness-static', action='store_true', help='If set, compute the ')
    parser.add_argument('--gni', action='store_true', help='If set, compute the Gradient-Noise Interaction quantity')

    # Measurement settings (secondary)
    parser.add_argument('--fisher', action='store_true',
                        help='If set, compute Fisher information matrix eigenvalue. Currently only works with one-dim output')
    parser.add_argument('--param_distance', action='store_true',
                        help='If set, compute the distance from the reference weights')
    parser.add_argument('--param_file', type=str, default=None,
                        help='Path to reference parameters for computing parameter distance')
    parser.add_argument('--final', action='store_true',
                        help='If set, compute the lambda_max and batch sharpness at the end')

    parser.add_argument('--results_rarely', action='store_true',
                        help='If set, results will be recorded less frequently')

    # Noise configuration
    parser.add_argument('--gd_noise', type=str, default=None,
                        help='Do GD, but with gaussian noise to simulate SGD. Supoprted noises: sgd, diag, iso, const')
    parser.add_argument('--noise_mag', type=float, default=None, help='The noise magnitude for the constant noise')

    # Randomness settings
    parser.add_argument('--dataset_seed', type=int, default=888, help='Random seed for dataset preparation')
    parser.add_argument('--init_seed', type=int, default=8888, help='Random seed for network initialization')

    args = parser.parse_args()

    #### deal with all the arguments
    # set the parameters
    batch_size = args.batch
    dataset = args.dataset
    device = (T.device('cuda') if T.cuda.is_available() else 'cpu')
    print("device:", device)

    if args.steps is not None and args.epochs is not None:
        raise ValueError("You should provide either epochs or steps, not both")

    ### set which values to compute ####
    measurements = {name for name, enabled in [
        ('lmax', args.lambdamax),
        ('batch_lmax', args.batch_lambdamax),
        ('batch_sharpness', args.batch_sharpness),
        ('batch_sharpness_static', args.batch_sharpness_static),
        ('gni', args.gni),
        ('fisher', args.fisher),
        ('final', args.final),
        ('param_distance', args.param_distance),
        ('batch_sharpness_expectation', args.batch_sharpness_expectation),
    ] if enabled}

    print("measurements:", measurements)
    #### result storage ####
    RES_FOLDER.mkdir(parents=True, exist_ok=True)
    run_folder = initialize_folders(args, RES_FOLDER)

    if args.cont_folder is not None:
        run_folder, step_to_start = run_folder
    else:
        step_to_start = 0

    #### prepare loss #####
    if args.loss == 'mse':
        loss_fn = SquaredLoss()
    elif args.loss == 'ce':
        loss_fn = nn.CrossEntropyLoss()

    ##### Prepare dataset and model ####
    dataset_presets = get_dataset_presets()
    model_presets = get_model_presets()

    ### Prepare dataset ###
    data = prepare_dataset(dataset, DATASET_FOLDER, args.num_data, args.classes, args.dataset_seed, loss_type=args.loss)

    ### Prepare model ###
    name = args.model
    params = model_presets[name]['params']
    params['input_dim'] = dataset_presets[dataset]['input_dim']
    # output dim differs if we have different amount of classes
    if args.classes:
        params['output_dim'] = len(args.classes)
    else:
        params['output_dim'] = dataset_presets[dataset]['output_dim']  # Use default from preset

    params['input_channels'] = dataset_presets[dataset]['input_channels']
    params['image_size'] = dataset_presets[dataset]['image_size']

    net = prepare_net(
        model_type=model_presets[name]['type'],
        params=params
    )

    #### Initialize net #####
    if not args.no_init:
        initialize_net(net, scale=args.init_scale, seed=args.init_seed)

    #### Load the model if continuing ####
    if args.cont_folder is not None:
        cont_folder = Path(RES_FOLDER / args.cont_folder)
        state_file = cont_folder / 'checkpoints' / f'net_{args.cont_epoch}.pt'
        net.load_state_dict(T.load(state_file, map_location=device))

    #### Distance from the reference weights ####
    # Load the reference parameters to calculate the distance from (if provided)
    param_reference = None
    if args.param_distance:
        if args.param_file is None:
            # Create a zero vector as a reference if no param_file is provided
            print("No parameter file provided. Creating a zero vector as reference.")
            param_reference = []
            for param in net.parameters():
                param_reference.append(torch.zeros_like(param).flatten())
            param_reference = torch.cat(param_reference)
    if args.param_file is not None:
        param_reference = T.load(args.param_file, map_location=device)
        # param_reference = param_reference['model_state_dict']
        # param_reference = {k: v.to(device) for k, v in param_reference.items()}

    ### Prepare optimizer ###
    optimizer = prepare_optimizer(
        net=net,
        lr=args.lr,
        momentum=args.momentum,
        adam=args.adam,
        scalar_rmsprop=args.scalar_rmsprop,
        rmsprop=args.rmsprop,
        rmsprop_epsilon = args.rmsprop_epsilon,
        alpha=args.rmsprop_alpha,
        bias_correction=args.bias_correction
    )

    # Train
    train(
        net=net,
        optimizer=optimizer,
        data=data,
        max_epochs=args.epochs,
        max_steps=args.steps,
        batch_size=args.batch,
        save_to=run_folder,
        device=device,
        physical_batch_size=args.physical_batch_size,
        lmax_max_size=args.lmax_max_size,
        gni_max_size=args.gni_max_size,
        loss_fn=loss_fn,
        verbose=True,
        stop_loss=args.stop_loss,
        initial_sharpness=args.init_sharp,
        epoch_to_start=args.cont_epoch,
        step_to_start=step_to_start,
        sharpness_every=args.sharp_every,
        gd_noise=args.gd_noise,
        noise_magnitude=args.noise_mag,
        results_rarely=args.results_rarely,
        measurements=measurements,
        gradient_clipping=args.gradient_clipping,
        use_amp=args.amp,
        warm_start=args.warm_start
    )
