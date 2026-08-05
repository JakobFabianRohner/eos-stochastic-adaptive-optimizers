import os
import time
from typing import Optional

import torch as T
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from einops import rearrange, repeat
from torch import linalg as LA
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

__all__ = ['param_vector', 'param_length', 'flatt', 'grads_vector', 
           'calculate_all_the_grads', 'compute_lambdamax', 'compute_grad_H_grad', 
           'compute_eigenvalues', 'calculate_averaged_lambdamax', 'create_ntk', 
           'compute_fisher_eigenvalues', 'calculate_averaged_gHg_old', 'calculate_all_net_grads',
           'calculate_averaged_grad_H_grad', 'calculate_averaged_gni',
           'calculate_accuracy', 'calculate_param_distance', 'compute_lambdamax_batched']


def param_vector(net):
    '''
    Returns a vector of all the parameters of the network
    '''
    # params = list(net.parameters())
    param_vector = T.cat([p.flatten() for p in net.parameters()])
    return param_vector

def param_length(net):
    '''
    Returns the number of parameters in the network
    '''
    params = list(net.parameters())
    return sum([p.numel() for p in params])

def flatt(vectors):
    '''
    Flattens a list of vectors into a single vector
    '''
    return T.cat([v.flatten() for v in vectors])


def grads_vector(net):  
    # pull out all the gradients from a network as one vector
    grads = []
    for p in net.parameters():
        grads.append(p.grad.flatten().detach().clone())
    return T.cat(grads)


def calculate_param_distance(net, reference_params, p=2):
    """
    Calculate the distance between current network parameters and reference parameters.
    
    Args:
        net (nn.Module): Neural network model
        reference_params (Tensor): Flattened reference parameters (from param_vector())
        p (int, optional): The norm degree. Default: 2 for Euclidean distance
    
    Returns:
        Tensor: The p-norm distance between current and reference parameters
    """
    with torch.no_grad():
        current_params = param_vector(net)
        return T.linalg.vector_norm(current_params - reference_params, ord=p)


def calculate_all_the_grads(net, X, Y, loss_fn, optimizer, storage_device=None):
    # device = net.parameters().__next__().device

    grads = [] # datapoint, parameter
    for x, y in zip(X, Y):
        optimizer.zero_grad()
        y_pred = net(x.unsqueeze(0)).squeeze(dim=-1)
        loss = loss_fn(y_pred, y.unsqueeze(0))
        loss.backward()
        detached_grads = grads_vector(net).detach()
        if storage_device:
            detached_grads = detached_grads.to(storage_device)
        grads.append(detached_grads)
    
    return T.stack(grads)


def calculate_accuracy(predictions, targets):
    """
    Calculate the accuracy given the model predictions and target labels.
    
    Args:
        predictions: tensor of shape (num_samples, num_classes) with model predictions
        targets: tensor of shape (num_samples, num_classes) with one-hot encoded labels
                or tensor of shape (num_samples,) with class indices
    
    Returns:
        accuracy: float representing the accuracy (0.0 to 1.0)
    """
    if len(predictions.shape) > 1 and predictions.shape[1] > 1:
        # Get the predicted class (highest value in each row)
        # this is if we have all the classes
        pred_classes = torch.argmax(predictions, dim=1)
    else:
        # Get the predicted class (sign of the prediction)
        # this is if we have only two classes
        pred_classes = torch.sign(predictions).long()

    
    
    # Check if targets are one-hot encoded or class indices
    if len(targets.shape) > 1 and targets.shape[1] > 1:
        # One-hot encoded targets
        true_classes = torch.argmax(targets, dim=1)
    else:
        # Class indices (1D tensor)
        if len(targets.shape) == 1:
            true_classes = torch.round(targets).long()
        else:
            true_classes = targets.long()
    
    # Compare and compute accuracy
    correct = (pred_classes == true_classes).sum().item()
    total = targets.size(0)
    
    return correct / total


def compute_lambdamax(loss, net, max_iterations = 100, 
                    
                      epsilon = 1e-3,
                      init_vector = None,
                      batched = None,
                      compute_gHg: bool = False,
                      return_ghg_gg_separately: bool = False):
    """
    Computes the sharpness (maximum eigenvalue of the Hessian) of the loss function at the current point using power iteration method.

    Args:
        loss (Tensor): The loss value at the current point
        net (nn.Module): The neural network model
        max_iterations (int, optional): Maximum number of power iterations. Defaults to 100.
        epsilon (float, optional): Convergence threshold for eigenvalue computation. Defaults to 1e-3.
        init_vector (Tensor, optional): Initial vector for power iteration. If None, uses gradient. Defaults to None.
        batched (Any, optional): Unused parameter. Defaults to None.
        compute_gHg (bool, optional): Whether to compute gHg (gradient-Hessian-gradient) value. Defaults to False.
        return_ghg_gg_separately (bool, optional): Whether to return gHg and g^2 separately. Defaults to False.

    Returns:
        Union[Tensor, Tuple[Tensor, Tensor], Tuple[Tensor, Tuple[Tensor, Tensor]]]:
            - If compute_gHg is False: Returns the maximum eigenvalue of the Hessian
            - If compute_gHg is True and return_ghg_gg_separately is False: Returns tuple of (maximum eigenvalue, gHg value)
            - If compute_gHg is True and return_ghg_gg_separately is True: Returns tuple of (maximum eigenvalue, (gHg, g^2))

    Note:
        The function uses power iteration method to compute the maximum eigenvalue
        of the Hessian matrix without explicitly forming the matrix.
        The computation stops when the relative change in eigenvalue is less than epsilon
        or when max_iterations is reached.
    """
    device = next(net.parameters()).device

    if return_ghg_gg_separately and not compute_gHg:
        raise ValueError("return_ghg_gg_separately can only be True if compute_gHg is True")

    # random init vector
    # TODO: start with the gradient as the initial vector
    size = param_length(net)
    if init_vector is None:
        v = T.rand(size, device=device)*2 - 1
    else:
        v = init_vector
    v = v / T.linalg.vector_norm(v)


    # compute gradient and keep it
    params = list(net.parameters())
    grads = torch.autograd.grad(loss, params, create_graph=True)
    grads_vector = flatt(grads)

    size = param_length(net)
    if init_vector is None:
        # v = T.rand(size, device=device)*2 - 1
        v = grads_vector.detach()
    else:
        v = init_vector
    v = v / T.linalg.vector_norm(v)

    # compute the gHg
    if compute_gHg:
        step_vector = grads_vector.detach()
        grad_step = T.dot(grads_vector, step_vector)
        Hv = T.autograd.grad(grad_step, params, retain_graph=True)
        Hv = flatt(Hv).detach()
        
        if not return_ghg_gg_separately:
            gHg = T.dot(step_vector, Hv) / T.dot(step_vector, step_vector)
        else:
            gHg = T.dot(step_vector, Hv)
            norm_g = T.dot(step_vector, step_vector)


    # grad_vector as init_vector, since it is very close to the eigenvector
    # v = grads_vector.detach()

    # repetitive procedure:
    # compute Hv, normalize, repeat
    eigenval = -10
    eigenvals = [-100, -20]
    for i in range(max_iterations):
        grad_v = T.dot(grads_vector, v)
        Hv = flatt(T.autograd.grad(grad_v, params, retain_graph=True))
        with T.no_grad():
            v = Hv / T.linalg.vector_norm(Hv)
            v = v.detach()
            eigenval = T.dot(Hv, v) / T.dot(v, v)
        old_eigenval = eigenvals[-2]
        eigenvals.append(eigenval)

        if abs(eigenval - old_eigenval) / eigenval < epsilon:
            break

    if compute_gHg:
        if return_ghg_gg_separately:
            return eigenval, (gHg, norm_g)
        return eigenval, gHg

    return eigenval


def compute_hvp_on_subset(
        network: nn.Module,
        loss_fn: nn.Module,
        data_subset: tuple[torch.Tensor, torch.Tensor],
        vector: torch.Tensor,
        physical_batch_size: int
) -> torch.Tensor:
    """
    Computes the Hessian-vector product (H*v) on a given data subset
    by iterating over it in memory-safe physical batches.
    """
    network.eval()  # Set model to evaluation mode
    device = next(network.parameters()).device

    # 1. Detect the current precision of the network
    net_dtype = next(network.parameters()).dtype

    # Unpack the data subset
    X_subset, Y_subset = data_subset
    n_subset = len(X_subset)

    # Helper to flatten network parameters into a single vector
    parameters_to_vector = lambda params: torch.cat([p.reshape(-1) for p in params])

    p_vector_len = sum(p.numel() for p in network.parameters())
    hvp = torch.zeros(p_vector_len, device=device)

    # Use a DataLoader for convenient batching of the subset
    subset_dataset = TensorDataset(X_subset, Y_subset)
    data_loader = DataLoader(subset_dataset, batch_size=physical_batch_size)

    for X_batch, Y_batch in data_loader:
        # Move mini-batch to the correct device
        X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)

        # 3. If elevated to Float64, dynamically elevate the batch data too
        if net_dtype == torch.float64:
            X_batch = X_batch.double()
            if Y_batch.is_floating_point():
                Y_batch = Y_batch.double()

        #print(network(X_batch).squeeze(dim=-1).shape)
        #print(Y_batch.shape)
        loss = loss_fn(network(X_batch).squeeze(dim=-1), Y_batch) * (len(X_batch) / n_subset)

        # First gradient calculation (∇L)
        grads = torch.autograd.grad(loss, inputs=network.parameters(), create_graph=True)
        grad_vector = parameters_to_vector(grads)

        # Dot product with the iteration vector `v`
        dot_product = torch.dot(grad_vector, vector)

        # Second gradient calculation (∇(∇L ⋅ v)), which is H*v for this mini-batch
        hvp_batch = torch.autograd.grad(dot_product, inputs=network.parameters(), retain_graph=False)

        # Accumulate the results from each mini-batch
        hvp += parameters_to_vector(hvp_batch)

        del loss, grads, grad_vector, dot_product, hvp_batch

    return hvp


def compute_lambdamax_batched(
        net: nn.Module,
        loss_fn: nn.Module,
        data_subset: tuple[torch.Tensor, torch.Tensor],
        physical_batch_size: int,
        max_iterations: int = 100,
        epsilon: float = 1e-4,
        init_vector: torch.Tensor = None
) -> float:
    """
    Computes the max eigenvalue (sharpness) on a large data subset using power iteration
    with memory-safe batching via `physical_batch_size`.
    """
    device = next(net.parameters()).device
    p_vector_len = sum(p.numel() for p in net.parameters())

    # 1. Initialize a random vector `v` for power iteration
    if init_vector is None:
        v = torch.randn(p_vector_len, device=device)
    else:
        v = init_vector.to(device)
    v /= torch.linalg.vector_norm(v)

    eigenval = torch.tensor(0., device=device)
    for _ in range(max_iterations):
        # 2. Compute H*v on the subset in a memory-safe way
        Hv = compute_hvp_on_subset(net, loss_fn, data_subset, v, physical_batch_size)

        # 3. Rayleigh quotient update to estimate the eigenvalue
        new_eigenval = torch.dot(Hv, v)

        # 4. Check for convergence
        if torch.abs(new_eigenval - eigenval) < epsilon:
            eigenval = new_eigenval
            break
        eigenval = new_eigenval

        # 5. Update the vector for the next iteration
        v = Hv / torch.linalg.vector_norm(Hv)

    return eigenval.item()


def get_rmsprop_preconditioner_sqrt(optimizer):
    """
    Extracts D = P_t^{1/2} = sqrt(eta / (sqrt(nu_hat) + eps)) from RMSProp state.
    Returns a flattened tensor representing D. Supports on-the-fly bias correction.
    """
    D_vectors = []

    for group in optimizer.param_groups:
        #lr = group['lr']
        eps = group.get('eps', 1e-8)
        alpha = group.get('alpha', 0.99)
        # Safely fetch from param_groups since your __init__ puts it there
        bias_correction = group.get('bias_correction', False)
        first_v_hat_val = None

        for p in group['params']:
            if p.requires_grad:
                state = optimizer.state[p]

                # RMSprop stores the moving average in 'square_avg'
                v = state.get('v', torch.zeros_like(p))
                step = state.get('step', 0)

                # PyTorch sometimes stores step as a 0-d tensor internally
                step_val = step.item() if isinstance(step, torch.Tensor) else step

                # --- ON-THE-FLY BIAS CORRECTION ---
                if bias_correction and step_val > 0:
                    v_hat = v / (1.0 - (alpha ** step_val))
                else:
                    v_hat = v

                if first_v_hat_val is None:
                    # Locks in the value on the very first parameter only
                    first_v_hat_val = v_hat.flatten()[0].item()
                # D = sqrt( lr / (sqrt(nu_hat) + eps) )
                D_p = torch.sqrt(1 / (torch.sqrt(v_hat) + eps))
                D_vectors.append(D_p.flatten())

    return torch.cat(D_vectors), first_v_hat_val

#generalized version for both rmsprop and adam!
def get_optimizer_preconditioner_Pt(optimizer):
    """
    Extracts the exact preconditioner P_t vector from the optimizer.
    Works dynamically for SpecialInitRMSprop, PyTorch RMSprop, SpecialInitAdam, and PyTorch Adam.
    """
    P_vectors = []
    first_v_hat_val = None

    for group in optimizer.param_groups:
        eps = group.get('eps', 1e-7)
        is_adam = 'betas' in group
        bias_correction = group.get('bias_correction', is_adam) # Default to True for Adam

        if is_adam:
            beta1, beta2 = group['betas']
        else:
            beta1 = 0.0
            beta2 = group.get('alpha', 0.99)

        for p in group['params']:
            if p.requires_grad:
                state = optimizer.state.get(p, {})
                step = state.get('step', 0)
                step_val = step.item() if isinstance(step, torch.Tensor) else step

                # Fetch v depending on standard vs custom optimizers
                v = state.get('v_corrected', state.get('v', state.get('exp_avg_sq', state.get('square_avg', torch.zeros_like(p)))))

                # If the optimizer hasn't stepped, default to eps
                if step_val == 0:
                    P_vectors.append(torch.full_like(p, eps).flatten())
                    continue

                # On-the-fly bias correction for v (if not already corrected by SpecialInitAdam/RMSprop)
                if bias_correction and 'v_corrected' not in state:
                    v_hat = v / (1.0 - (beta2 ** step_val))
                else:
                    v_hat = v

                if first_v_hat_val is None:
                    first_v_hat_val = v_hat.flatten()[0].item()

                # Construct P_t
                if is_adam and bias_correction:
                    P_t = (1.0 - (beta1 ** step_val)) * (torch.sqrt(v_hat) + eps)
                else:
                    P_t = torch.sqrt(v_hat) + eps

                P_vectors.append(P_t.flatten())

    return torch.cat(P_vectors), first_v_hat_val


def get_preconditioner_sqrt(optimizer):
    """
    Extracts D = P_t^{-1/2} from optimizer state.
    Used exclusively for the symmetric trick in compute_effective_lambdamax.
    """
    P_t_vector, first_v_val = get_optimizer_preconditioner_Pt(optimizer)

    # Calculate D = P_t^{-1/2}
    D_vector = torch.sqrt(1.0 / P_t_vector)

    return D_vector, first_v_val

def compute_effective_lambdamax(network: torch.nn.Module,
                                loss_fn: torch.nn.Module,
                                data_subset: tuple[torch.Tensor, torch.Tensor],
                                optimizer: torch.optim.Optimizer,
                                physical_batch_size: int,
                                v0: torch.Tensor = None,
                                num_iters: int = 15) -> tuple[float, torch.Tensor]:
    """
    Calculates effective sharpness using the symmetric trick and warm-starting.
    Relies on your existing `compute_hvp_on_subset` for the heavy lifting.
    """
    network.eval()
    device = next(network.parameters()).device

    # 1. Get preconditioner vector D (matches network.parameters() order exactly)
    D, v_hat_0 = get_preconditioner_sqrt(optimizer)
    D = D.to(device)

    # 2. Warm-start or initialize random eigenvector
    if v0 is None:
        v = torch.randn_like(D)
    else:
        v = v0
    v = v / torch.norm(v)

    # Standard Power Iteration
    for _ in range(num_iters):
        # Step A: Multiply by D
        u = D * v

        # Step B: Compute H*u using your existing memory-safe subset function
        hvp_raw = compute_hvp_on_subset(
            network=network,
            loss_fn=loss_fn,
            data_subset=data_subset,
            vector=u,
            physical_batch_size=physical_batch_size
        )

        # Step C: Multiply by D again
        Hv = D * hvp_raw

        # Calculate current eigenvalue (Rayleigh quotient)
        eigenvalue = torch.dot(v, Hv)

        # Normalize the vector for the next iteration
        v = Hv / torch.norm(Hv)

    return eigenvalue.item(), v_hat_0


def compute_effective_lambdamax_lanczos(network: torch.nn.Module,
                                        loss_fn: torch.nn.Module,
                                        data_subset: tuple[torch.Tensor, torch.Tensor],
                                        optimizer: torch.optim.Optimizer,
                                        physical_batch_size: int,
                                        v0: np.ndarray = None,
                                        tol: float = 1e-3,
                                        num_iters: int = 100) -> tuple[float, float]:
    network.eval()
    device = next(network.parameters()).device

    D, v_hat_0 = get_preconditioner_sqrt(optimizer)
    # 1. Force the D matrix into Float64
    D = D.to(device).double()
    n_params = D.numel()

    # 2. Elevate the entire network to Float64
    network.double()

    def matvec(v_np):
        # SciPy provides Float64 by default now; move to GPU
        v_torch = torch.from_numpy(v_np).to(device).double()

        u = D * v_torch

        hvp_raw = compute_hvp_on_subset(
            network=network,
            loss_fn=loss_fn,
            data_subset=data_subset,
            vector=u,
            physical_batch_size=physical_batch_size
        )

        Hv = D * hvp_raw
        return Hv.cpu().numpy()

    # 3. Tell SciPy we are officially operating in 64-bit space
    H_op = LinearOperator((n_params, n_params), matvec=matvec, dtype=np.float64)

    try:
        if v0 is not None:
            v0 = v0.astype(np.float64)

        eigenvalues = eigsh(H_op, k=1, which='LA', v0=v0, tol=tol, maxiter=num_iters, return_eigenvectors=False)
        result = float(eigenvalues[0])

    except Exception as e:
        print(f"Lanczos failed: {e}")
        result = float('nan')

    finally:
        # 4. CRITICAL: Always return the network back to Float32 so your training loop doesn't break!
        network.float()

    return result, v_hat_0

def compute_lambdamax_batched_lanczos(net: torch.nn.Module,
                                      loss_fn: torch.nn.Module,
                                      data_subset: tuple[torch.Tensor, torch.Tensor],
                                      physical_batch_size: int,
                                      max_iterations: int = 100,
                                      epsilon: float = 1e-4) -> float:
    """
    Calculates the true maximum eigenvalue of the Hessian using SciPy's Lanczos algorithm.
    Includes safety locks for 32-bit floats to prevent ARPACK/CUDA memory corruption.
    """
    net.eval()
    device = next(net.parameters()).device

    # Count total parameters for the LinearOperator dimensions
    n_params = sum(p.numel() for p in net.parameters())

    def matvec(v_np):
        # SciPy hands us a numpy array. Move it to PyTorch/GPU as float32.
        v_torch = torch.from_numpy(v_np).float().to(device)

        # Compute H*v using your existing memory-safe subset function
        hvp = compute_hvp_on_subset(
            network=net,
            loss_fn=loss_fn,
            data_subset=data_subset,
            vector=v_torch,
            physical_batch_size=physical_batch_size
        )

        # FIX 1: Explicitly cast back to the exact dtype SciPy/ARPACK handed us
        return hvp.cpu().numpy().astype(v_np.dtype)

    # FIX 2: Explicitly tell SciPy we are operating in 32-bit float space
    H_op = LinearOperator((n_params, n_params), matvec=matvec, dtype=np.float32)

    try:
        eigenvalues = eigsh(H_op,
                            k=1,
                            which='LA',
                            tol=epsilon,
                            maxiter=max_iterations,
                            return_eigenvectors=False)
        return float(eigenvalues[0])
    except Exception as e:
        print(f"Lanczos failed to converge: {e}")
        return float('nan')


def compute_grad_H_grad(loss, net, grad_already_there: bool = False,
                        return_ghg_gg_separately: bool = False):
    device = next(net.parameters()).device

    # compute gradient and keep it
    params = list(net.parameters())
    if not grad_already_there:
        grads = torch.autograd.grad(loss, params, create_graph=True)
    else:
        grads = [p.grad for p in params]
    grads_vector = flatt(grads)

    # compute Hessian vector product
    # grads_vector = T.cat([g.flatten() for g in grads])
    step_vector = grads_vector.detach()
    grad_step = T.dot(grads_vector, step_vector)
    Hv = T.autograd.grad(grad_step, params, retain_graph=False)
    Hv = flatt(Hv).detach()

    if return_ghg_gg_separately:
        return T.dot(step_vector, Hv), T.dot(step_vector, step_vector)
    return T.dot(step_vector, Hv) / T.dot(step_vector, step_vector)


def compute_batch_sharpness_and_effective_batch_sharpness_safe(net, X_batch, Y_batch, loss_fn, loss, optimizer,
                                                               P_t_vector):
    params = [p for group in optimizer.param_groups for p in group['params'] if p.requires_grad]

    # Calculate initial gradients using the loss passed into the function
    grads = T.autograd.grad(loss, params, create_graph=True)
    grads_vector = flatt(grads)
    g_detached = grads_vector.detach()

    # Determine if we are using Adam and get the directional vector
    direction_vectors = []
    is_adam = any('betas' in group for group in optimizer.param_groups)

    if is_adam:
        for group in optimizer.param_groups:
            beta1, _ = group['betas']
            bias_correction = group.get('bias_correction', True)

            for p, g in zip(group['params'], grads):
                state = optimizer.state.get(p, {})
                step = state.get('step', 0) + 1
                m_t = state.get('m', torch.zeros_like(p))
                m_next = beta1 * m_t + (1 - beta1) * g.detach()
                if bias_correction:
                    m_next = m_next / (1 - beta1 ** step)
                direction_vectors.append(m_next.flatten())
        direction_vector = T.cat(direction_vectors)
    else:
        direction_vector = g_detached

    dot_std = T.dot(grads_vector, direction_vector)

    # =========================================================
    # ADAM: Safe Two-Pass Method (Saves VRAM)
    # =========================================================
    if is_adam:
        # Pass 1: retain_graph=False!
        Hv_std_tuple = T.autograd.grad(dot_std, params, retain_graph=False)
        Hv_std = flatt(Hv_std_tuple).detach()

        sq_dir_norm = T.dot(direction_vector, direction_vector)
        standard_sharpness = T.dot(direction_vector, Hv_std) / sq_dir_norm

        # Completely delete the first graph to free memory
        del grads, grads_vector, dot_std, Hv_std_tuple

        # Pass 2: Recompute the forward pass for Effective Sharpness
        preds2 = net(X_batch).squeeze(dim=-1)
        loss2 = loss_fn(preds2, Y_batch)
        grads2 = T.autograd.grad(loss2, params, create_graph=True)
        grads_vector2 = flatt(grads2)

        # Pass 2A: Adam Effective Sharpness (Momentum)
        p_vec = (direction_vector / P_t_vector).detach()
        dot_precond = T.dot(grads_vector2, p_vec)

        # retain_graph=True since we need to do one more backward pass
        Hv_precond_tuple = T.autograd.grad(dot_precond, params, retain_graph=True)
        Hv_precond = flatt(Hv_precond_tuple).detach()

        eff_sharpness_mom = (T.dot(p_vec, Hv_precond) / T.dot(direction_vector, p_vec))

        # Pass 2B: Pure RMSprop-style Effective Sharpness (Gradient)
        p_vec_g = (g_detached / P_t_vector).detach()
        dot_precond_g = T.dot(grads_vector2, p_vec_g)

        # retain_graph=False for the final pass
        Hv_precond_tuple_g = T.autograd.grad(dot_precond_g, params, retain_graph=False)
        Hv_precond_g = flatt(Hv_precond_tuple_g).detach()

        eff_sharpness = (T.dot(p_vec_g, Hv_precond_g) / T.dot(g_detached, p_vec_g))

        del preds2, loss2, grads2, grads_vector2, dot_precond, Hv_precond_tuple, dot_precond_g, Hv_precond_tuple_g

    # =========================================================
    # NON-ADAM: Fast Single-Pass Method (Original Behavior)
    # =========================================================
    else:
        # Pass 1: retain_graph=True
        Hv_std_tuple = T.autograd.grad(dot_std, params, retain_graph=True)
        Hv_std = flatt(Hv_std_tuple).detach()

        sq_dir_norm = T.dot(direction_vector, direction_vector)
        standard_sharpness = T.dot(direction_vector, Hv_std) / sq_dir_norm

        # Pass 2: Gradient-based effective sharpness
        p_vec = (direction_vector / P_t_vector).detach()
        dot_precond = T.dot(grads_vector, p_vec)

        # retain_graph=False for the final one
        Hv_precond_tuple = T.autograd.grad(dot_precond, params, retain_graph=False)
        Hv_precond = flatt(Hv_precond_tuple).detach()

        eff_sharpness = (T.dot(p_vec, Hv_precond) / T.dot(direction_vector, p_vec))

        # Make the NaN a tensor so .item() doesn't crash in the return statement
        eff_sharpness_mom = T.tensor(float('nan'))

        del grads, grads_vector, dot_std, Hv_std_tuple, dot_precond, Hv_precond_tuple

    sq_grad_norm = T.dot(g_detached, g_detached)

    # Returning in the exact requested order
    return standard_sharpness.item(), eff_sharpness.item(), eff_sharpness_mom.item(), sq_grad_norm.item()


def compute_batch_sharpness_and_effective_batch_sharpness(loss, optimizer, P_t_vector):
    params = [p for group in optimizer.param_groups for p in group['params'] if p.requires_grad]

    grads = T.autograd.grad(loss, params, create_graph=True)
    grads_vector = flatt(grads)
    g_detached = grads_vector.detach()

    # =========================================================
    # Determine the step direction vector (m_{t+1} for Adam, g for others)
    # =========================================================
    direction_vectors = []
    is_adam = any('betas' in group for group in optimizer.param_groups)

    if is_adam:
        for group in optimizer.param_groups:
            beta1, _ = group['betas']
            bias_correction = group.get('bias_correction', True)

            for p, g in zip(group['params'], grads):
                state = optimizer.state.get(p, {})
                # +1 because the optimizer step hasn't actually happened yet
                step = state.get('step', 0) + 1

                m_t = state.get('m', torch.zeros_like(p))

                # Calculate future momentum: m_{t+1}
                m_next = beta1 * m_t + (1 - beta1) * g.detach()

                # Apply bias correction: \hat{m}_{t+1}
                if bias_correction:
                    m_next = m_next / (1 - beta1 ** step)

                direction_vectors.append(m_next.flatten())

        direction_vector = T.cat(direction_vectors)
    else:
        # For RMSprop and SGD, the directional vector is just the gradient
        direction_vector = g_detached

    # =========================================================
    # A. STANDARD BATCH SHARPNESS
    # =========================================================
    dot_std = T.dot(grads_vector, direction_vector)
    # retain_graph=True because we need the graph for the effective sharpness pass
    Hv_std_tuple = T.autograd.grad(dot_std, params, retain_graph=True)
    Hv_std = flatt(Hv_std_tuple).detach()

    sq_dir_norm = T.dot(direction_vector, direction_vector)
    standard_sharpness = T.dot(direction_vector, Hv_std) / sq_dir_norm

    # =========================================================
    # B. EFFECTIVE BATCH SHARPNESS
    # =========================================================
    p = (direction_vector / P_t_vector).detach()
    dot_precond = T.dot(grads_vector, p)

    if is_adam:
        # Pass 2A: Adam Effective Sharpness (Momentum)
        # retain_graph=True since we need to do one more backward pass
        Hv_precond_tuple = T.autograd.grad(dot_precond, params, retain_graph=True)
        Hv_precond = flatt(Hv_precond_tuple).detach()
        eff_sharpness_mom = (T.dot(p, Hv_precond) / T.dot(direction_vector, p))

        # Pass 2B: Pure RMSprop-style Effective Sharpness (Gradient)
        p_g = (g_detached / P_t_vector).detach()
        dot_precond_g = T.dot(grads_vector, p_g)

        # retain_graph=False for the final pass
        Hv_precond_tuple_g = T.autograd.grad(dot_precond_g, params, retain_graph=False)
        Hv_precond_g = flatt(Hv_precond_tuple_g).detach()
        eff_sharpness = (T.dot(p_g, Hv_precond_g) / T.dot(g_detached, p_g))
    else:
        # Pass 2: Fast Single-Pass Method (Original Behavior)
        # retain_graph=False for the final one
        Hv_precond_tuple = T.autograd.grad(dot_precond, params, retain_graph=False)
        Hv_precond = flatt(Hv_precond_tuple).detach()

        eff_sharpness = (T.dot(p, Hv_precond) / T.dot(direction_vector, p))

        # Make the NaN a tensor so .item() doesn't crash in the return statement
        eff_sharpness_mom = torch.tensor(float('nan'))

    # We still return the squared gradient norm for your logging
    sq_grad_norm = T.dot(g_detached, g_detached)

    return standard_sharpness.item(), eff_sharpness.item(), eff_sharpness_mom.item(), sq_grad_norm.item()


def get_safe_vt(optimizer):
    """
    Extracts v_t directly from the optimizer to avoid parameter ID mismatches.
    Leverages 'v_corrected' already computed by SpecialInitRMSprop.
    """
    v_t_list = []

    for group in optimizer.param_groups:
        for p in group['params']:
            if p.requires_grad:
                state = optimizer.state.get(p, {})

                # SpecialInitRMSprop saves 'v_corrected' if bias_correction=True
                # Otherwise, it relies on 'v'. Fall back to zeros only if step hasn't happened.
                v = state.get('v_corrected', state.get('v', torch.zeros_like(p)))
                v_t_list.append(v)

    return v_t_list


def compute_eigenvalues(operator, size, device, iterations=100, epsilon=1e-3):
    # compute eigenvalues using power method
    # matrix is a function that computes matrix-vector product
    with T.no_grad():
        v = T.rand(size, device=device)
        v = v / T.linalg.norm(v)

        eigenval = -10
        for _ in range(iterations):
            Av = operator(v)
            v_new = Av / T.linalg.norm(Av)
            eigenval_new = T.dot(v, Av)

            if T.linalg.norm(eigenval_new - eigenval) < epsilon:
                break
            
            v = v_new
            eigenval = eigenval_new

        return eigenval.item()


def calculate_averaged_lambdamax(net,
                              X,
                              Y,
                              loss_fn,
                              batch_size,
                              n_estimates = 500,
                              min_estimates = 10,
                              tolerance = 0.01, # st error of mean / mean
                              max_hessian_iters = 1000,
                              hessian_tolerance = 1e-3,
                              batched = None,
                              compute_gHg: bool = False
                              ): 
    
    
    sharpnesses = []

    if compute_gHg:
        gHg_values = []
    
    if batch_size is None:
        batch_size = len(X)
    

    for i in range(n_estimates):
        shuffle = T.randperm(len(X))
        random_idx = shuffle[:batch_size]

        X_batch = X[random_idx]
        Y_batch = Y[random_idx]


        loss = loss_fn(net(X_batch).squeeze(dim=-1), Y_batch)

        sharpness = compute_lambdamax(loss, 
                        net,
                        max_iterations=max_hessian_iters,
                        compute_gHg=compute_gHg,
                        epsilon=hessian_tolerance,
                        )
        if compute_gHg:
            sharpness, gHg = sharpness
            gHg = gHg.item()
            gHg_values.append(gHg)
        
        sharpness = sharpness.item()
        
        sharpnesses.append(sharpness)

        if batch_size >= len(X):
            break

        if len(sharpnesses) > min_estimates:
            mean = np.mean(sharpnesses)
            sem = np.std(sharpnesses) / np.sqrt(len(sharpnesses))

            if sem / mean < tolerance:
                break
    
    if compute_gHg:
        return sharpnesses, gHg_values
    return sharpnesses


def calculate_averaged_gHg_old(net,
                              X,
                              Y,
                              loss_fn,
                              batch_size,
                              n_estimates = 500,
                              min_estimates = 10,
                              tolerance = 0.01, # st error of mean / mean
                              ): 
    gHg_values = []
    

    for i in range(n_estimates):
        shuffle = T.randperm(len(X))
        random_idx = shuffle[:batch_size]

        X_batch = X[random_idx]
        Y_batch = Y[random_idx]


        loss = loss_fn(net(X_batch).squeeze(dim=-1), Y_batch)

        
        gHg = compute_grad_H_grad(loss, net)
        gHg = gHg.item()
        
        
        gHg_values.append(gHg)

        if batch_size >= len(X):
            break

        if len(gHg_values) > min_estimates:
            mean = np.mean(gHg_values)
            sem = np.std(gHg_values) / np.sqrt(len(gHg_values))

            if sem / mean < tolerance:
                break
    

    return gHg_values



def calculate_averaged_grad_H_grad(net,
                              X,
                              Y,
                              loss_fn,
                              batch_size,
                              n_estimates = 100,
                              min_estimates = 10,
                              tolerance = 0.01, # st error of mean / mean
                              ):
    '''
    Computes the fraction E[gHg] / E[g^2], rather than the previous E [gHg / g^2].
    Does a calculationg at a point
    '''
    gHg_values = []
    norm_g_values = []


    for i in range(n_estimates):
        shuffle = T.randperm(len(X))
        random_idx = shuffle[:batch_size]

        X_batch = X[random_idx]
        Y_batch = Y[random_idx]


        loss = loss_fn(net(X_batch).squeeze(dim=-1), Y_batch)


        gHg, norm_g = compute_grad_H_grad(loss, net)
        gHg = gHg.item()
        norm_g = norm_g.item()


        gHg_values.append(gHg)
        norm_g_values.append(norm_g)

        if batch_size >= len(X):
            break

        if len(gHg_values) > min_estimates:
            mean = np.mean(gHg_values)
            sem = np.std(gHg_values) / np.sqrt(len(gHg_values))

            if sem / mean < tolerance:
                break

    gHg_new = np.mean(gHg_values) / np.mean(norm_g_values)

    return gHg_new


def calculate_averaged_grad_H_grad_monte_carlo(net,
                                               X,
                                               Y,
                                               loss_fn,
                                               batch_size,
                                               optimizer=None,
                                               P_t_vector=None,
                                               n_estimates=500,
                                               min_estimates=10,
                                               eps=0.005,
                                               with_replacement=False,
                                               use_gauss_newton: bool = False,
                                               gauss_newton_loss_type: Optional[str] = None):
    """
    Computes normal expected batch sharpness and effective expected batch sharpness.
    Returns: (batch_sharpness_expectation, eff_batch_sharpness_expectation)
    """
    if use_gauss_newton:
        gn_loss_type = _infer_gauss_newton_loss_type(loss_fn, gauss_newton_loss_type)
    else:
        gn_loss_type = None

    batch_sharp_vals = []
    eff_batch_sharp_vals = []
    eff_batch_sharp_mom_vals = []

    entropy_seed = int((time.time() * 1000000) % (2 ** 32)) ^ os.getpid()
    rng = torch.Generator()
    rng.manual_seed(entropy_seed)

    for i in range(1, n_estimates + 1):
        shuffle = T.randperm(len(X), generator=rng)
        random_idx = shuffle[:batch_size]

        if with_replacement:
            random_idx = T.randint(0, len(X), (batch_size,), generator=rng)

        if batch_size > 128:
            torch.cuda.empty_cache()

        X_batch = X[random_idx]
        Y_batch = Y[random_idx]

        preds = net(X_batch).squeeze(dim=-1)
        loss = loss_fn(preds, Y_batch)

        # Calculate Sharpness and Effective Sharpness for this batch
        if P_t_vector is not None and optimizer is not None:
            # For adaptive optimizers like Adam/SpecialRMSprop
            b_sharp, eff_b_sharp, eff_b_sharp_mom, _ = compute_batch_sharpness_and_effective_batch_sharpness_safe(
                net=net, X_batch=X_batch, Y_batch=Y_batch, loss_fn=loss_fn,
                loss=loss, optimizer=optimizer, P_t_vector=P_t_vector
            )
            torch.cuda.synchronize()

            batch_sharp_vals.append(b_sharp)
            eff_batch_sharp_vals.append(eff_b_sharp)
            eff_batch_sharp_mom_vals.append(eff_b_sharp_mom)

        elif use_gauss_newton:
            b_sharp = compute_grad_gauss_newton_grad(
                loss, net, X_batch, Y_batch, loss_type=gn_loss_type
            ).item()
            batch_sharp_vals.append(b_sharp)
            eff_batch_sharp_vals.append(np.nan)
            eff_batch_sharp_mom_vals.append(np.nan)

        else:
            # For standard SGD or ScalarRMSprop
            b_sharp = compute_grad_H_grad(loss, net).item()
            batch_sharp_vals.append(b_sharp)
            eff_batch_sharp_vals.append(np.nan)
            eff_batch_sharp_mom_vals.append(np.nan)

        # --- Simplified Early Stopping ---
        # Because we are averaging the final ratios (Expectation Outside),
        # we can just use the standard error of the mean directly!
        if i >= min_estimates:
            # Use effective sharpness for stopping if it's an adaptive optimizer, otherwise fallback to standard
            target_vals = eff_batch_sharp_vals if (
                        P_t_vector is not None and optimizer is not None) else batch_sharp_vals

            mean_sharp = np.mean(target_vals)
            sem_sharp = np.std(target_vals, ddof=1) / np.sqrt(i)

            rse = sem_sharp / abs(mean_sharp)
            if rse < eps:
                break

        del preds, loss


    if len(batch_sharp_vals) == 0:
        raise RuntimeError("calculate_averaged_grad_H_grad received no samples.")

    # Return the averages
    return float(np.mean(batch_sharp_vals)), float(np.mean(eff_batch_sharp_vals)), float(
        np.mean(eff_batch_sharp_mom_vals))

_GAUSS_NEWTON_LOSS_ALIASES = {
    'ce': 'ce',
    'cross_entropy': 'ce',
    'crossentropy': 'ce',
    'mse': 'mse',
    'mean_squared_error': 'mse',
    'squared_loss': 'mse'
}


def _normalize_gauss_newton_loss_type(loss_type: str) -> str:
    if not isinstance(loss_type, str):
        raise TypeError("Gauss-Newton loss type override must be a string.")
    key = loss_type.replace('-', '_').lower()
    normalized = _GAUSS_NEWTON_LOSS_ALIASES.get(key)
    if normalized is None:
        raise ValueError(
            f"Unsupported Gauss-Newton loss type '{loss_type}'. "
            "Supported values: 'ce', 'cross_entropy', 'mse'."
        )
    return normalized


def _infer_gauss_newton_loss_type(loss_fn, override: Optional[str] = None) -> str:
    if override is not None:
        return _normalize_gauss_newton_loss_type(override)

    if isinstance(loss_fn, nn.CrossEntropyLoss):
        return 'ce'
    if loss_fn.__class__.__name__ == 'SquaredLoss' or isinstance(loss_fn, nn.MSELoss):
        return 'mse'

    raise ValueError(
        "Unable to infer Gauss-Newton loss type from the provided loss_fn. "
        "Pass gauss_newton_loss_type explicitly ('ce' or 'mse')."
    )


def compute_grad_gauss_newton_grad(
        loss,
        net,
        X_batch,
        Y_batch,
        *,
        loss_type: str,
        grad_already_there: bool = False,
        return_gcg_gg_separately: bool = False,
):
    normalized_loss_type = _normalize_gauss_newton_loss_type(loss_type)

    params = list(net.parameters())
    if not params:
        raise ValueError("compute_grad_gauss_newton_grad requires a model with parameters.")

    if not grad_already_there:
        grads = torch.autograd.grad(loss, params, create_graph=False)
    else:
        grads = [p.grad for p in params]
        if any(g is None for g in grads):
            grads = torch.autograd.grad(loss, params, create_graph=False)

    # Safely flatten gradients into a 1D vector
    grads_vector = torch.cat([g.contiguous().view(-1) for g in grads]).detach()
    if grads_vector.numel() == 0:
        raise ValueError("Gradient vector is empty; ensure the model has trainable parameters.")

    # Assumes ggn_matvec is imported/available in this file
    Gg = ggn_matvec(
        model=net,
        x=X_batch,
        y=Y_batch,
        v_flat=grads_vector,
        loss=normalized_loss_type,
        average_over_batch=True,
    ).detach()

    numerator = torch.dot(grads_vector, Gg)
    denominator = torch.dot(grads_vector, grads_vector)

    if return_gcg_gg_separately:
        return numerator, denominator

    return numerator / denominator

def calculate_averaged_gni(net,
                              X,
                              Y,
                              loss_fn,
                              batch_size,
                              n_estimates = 500,
                              min_estimates = 10,
                              tolerance = 0.01, # st error of mean / mean
                            #   max_hessian_iters = 1000,
                            #   hessian_tolerance = 1e-3,
                              batched = None,
                              compute_gHg: bool = False
                              ): 
    sharpnesses = []

    params = list(net.parameters())


    total_loss = loss_fn(net(X).squeeze(dim=-1), Y)

    total_grad = flatt(torch.autograd.grad(total_loss, params, create_graph=True))

    total_grad_detach = total_grad.detach()

    normalizer = T.dot(total_grad_detach, total_grad_detach).item()

    gHg_list = []


    for i in range(n_estimates):
        shuffle = T.randperm(len(X))
        random_idx = shuffle[:batch_size]

        X_batch = X[random_idx]
        Y_batch = Y[random_idx]


        loss = loss_fn(net(X_batch).squeeze(dim=-1), Y_batch)

        grads_vector = flatt(torch.autograd.grad(loss, params))
        step_vector = grads_vector.detach()

        total_grad_dot_step = T.dot(total_grad, step_vector)

        Hg = flatt(torch.autograd.grad(total_grad_dot_step, params, retain_graph=True))

        Hg = Hg.detach()

        gHg = T.dot(step_vector, Hg)

        gHg_list.append(gHg.item())


    quantity = np.mean(gHg_list) / normalizer

    return quantity





##### All THE FISHER STUFF

def calculate_all_net_grads(net, X):

    gradients = []
    params = list(net.parameters())

    for x in X:
        y = net(x.unsqueeze(0))
        # compute gradient
        grads = torch.autograd.grad(y, params)
        grads_vector = flatt(grads).detach()
        gradients.append(grads_vector)
    
    G = T.stack(gradients)
    del gradients
    return G



def create_ntk(net, X):
    params = list(net.parameters())

    gradients = []

    for x in X:
        y = net(x.unsqueeze(0))
        # compute gradient
        grads = torch.autograd.grad(y, params)
        grads_vector = flatt(grads).detach()
        gradients.append(grads_vector)
    
    G = T.stack(gradients)

    ntk = G @ G.T
    del G
    # f = lambda v: G.T @ (G @ v) / len(X)

    return ntk


def compute_fisher_eigenvalues(net, X):
    '''
    The trick here is that instead of computing the fisher information matrix, we compute the NTK
    They have the same eigenvalues, but NTK is size n_samples x n_samples, while FIM is size n_params x n_params
    '''

    ntk = create_ntk(net, X)
    # size = param_length(net)

    # device = next(net.parameters()).device
    # eigenval = compute_eigenvalues(operator, size, device, iterations=iterations, epsilon=epsilon)

    eigenval = T.lobpcg(ntk, k=1)
    eigenval = 2/len(X) * eigenval[0]

    return eigenval



