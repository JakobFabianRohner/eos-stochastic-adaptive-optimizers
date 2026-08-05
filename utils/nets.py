import torch as T
import torch
import torch.nn as nn
from torchvision.models.vision_transformer import VisionTransformer
from torch.optim.optimizer import Optimizer
import numpy as np

from utils.resnet_new import resnet8, resnet14, resnet20, ResNet
from utils.resnet_bn import resnet10 as resnet10_bn, ResNet as ResNetBN
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from utils.data import get_dataset_presets
from typing import Union
from pathlib import Path
from contextlib import contextmanager

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim = -1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout))
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x

# --- NEW: Transformer block without Normalization ---
class TransformerNoNorm(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            # The PreNorm wrapper is gone, but the residual connection remains.
            x = attn(ff(x)) + x # Note: Corrected order for standard transformer blocks
            x = ff(x) + x
        return x


# --- Main ViT Class ---
class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (class token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.Linear(patch_dim, dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)

        x = self.transformer(x)

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)
        return self.mlp_head(x)

# --- NEW: ViT Class without Normalization ---
class ViTNoNorm(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool='cls', channels=3, dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (class token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.Linear(patch_dim, dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        # Use the new TransformerNoNorm class
        self.transformer = TransformerNoNorm(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        # Remove LayerNorm from the classification head
        self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)

        x = self.transformer(x)

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)
        return self.mlp_head(x)

class TorchViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels=3, **kwargs):
        """
        A wrapper for the official torchvision.models.vision_transformer.VisionTransformer.
        This makes it compatible with the project's model preparation pipeline.
        """
        super().__init__()
        img_h, img_w = pair(image_size)
        patch_h, patch_w = pair(patch_size)

        # The official implementation requires square images and patches
        assert img_h == img_w, "Torchvision ViT requires square images."
        assert patch_h == patch_w, "Torchvision ViT requires square patches."

        self.vit_model = VisionTransformer(
            image_size=img_h,
            patch_size=patch_h,
            num_layers=depth,
            num_heads=heads,
            hidden_dim=dim,
            mlp_dim=mlp_dim,
            num_classes=num_classes,
        )
        self.vit_model.conv_proj = nn.Conv2d(
            in_channels=channels,
            out_channels=dim,
            kernel_size=patch_h,
            stride=patch_h
        )

    def forward(self, x):
        return self.vit_model(x)


def get_model_presets():
    model_presets = {
        'linear': {
            'type': 'linear',
            'params': {
                'hidden_dim': 512,
                'n_layers': 2
            }
        },
        'linear_s': {
            'type': 'linear',
            'params': {
                'hidden_dim': 256,
                'n_layers': 1,
                'bias': True
            }
        },
        'linear_l': {
            'type': 'linear',
            'params': {
                'hidden_dim': 512,
                'n_layers': 4
            }
        },
        'lin_tiny': {
            'type': 'linear',
            'params': {
                'hidden_dim': 2,
                'n_layers': 1
            }
        },
        'mlp': {
            'type': 'mlp',
            'params': {
                'hidden_dim': 512,
                'n_layers': 2
            }
        },
        'mlp2': {
            'type': 'mlp',
            'params': {
                'hidden_dim': 256,
                'n_layers': 2
            }
        },
        'mlp3': {
            'type': 'mlp',
            'params': {
                'hidden_dim': 256,
                'n_layers': 5
            }
        },
        'mlp_s': {
            'type': 'mlp',
            'params': {
                'hidden_dim': 256,
                'n_layers': 1
            }
        },
        'mlp_l': {
            'type': 'mlp',
            'params': {
                'hidden_dim': 512,
                'n_layers': 4
            }
        },
        'cnn': {
            'type': 'cnn',
            'params': {
                'hidden_dim': 512,
            }
        },
        'resnet': {
            'type': 'resnet',
            'params': {},
        },
        'resnet_bn': {
            'type': 'resnet_bn',
            'params': {},
        },
        'vit': {
            'type': 'vit',
            'params': {
                'patch_size': 4,  # 4x4 patches
                'dim': 256,  # Embedding dimension
                'depth': 3,  # Number of transformer blocks
                'heads': 4,  # Number of attention heads
                'mlp_dim': 512,  # Hidden dimension in the MLP
            }
        },
        'vit_no_normalization': {
            'type': 'vit_no_normalization', # This now points to our new model type
            'params': {
                'patch_size': 4,
                'dim': 256,
                'depth': 3,
                'heads': 4,
                'mlp_dim': 512,
            }
        },
        'vit_torch': {
            'type': 'vit_torch',
            'params': {
                'patch_size': 4,
                'dim': 256,
                'depth': 3,
                'heads': 4,
                'mlp_dim': 512,
            }
        },
    }
    return model_presets





class SquaredLoss(nn.modules.loss._Loss):
    '''
    Basically MSE, but doesn't average over the dimensions.
    With added support for sampling_vector (aka weighting of the samples, aka mask) the samples! 
    Used to do GD with noise to simulate SGD
    '''
    __constants__ = ['reduction']

    def __init__(self, size_average=None, reduce=None, reduction: str = 'mean',
                 ) -> None:
        super().__init__(size_average, reduce, reduction)

    def forward(self, input: T.Tensor, target: T.Tensor,
                sampling_vector: T.Tensor = None) -> T.Tensor:
        '''
        THE MASK NEEDS TO BE "NORMALIZED" - i.e. with expected value of 1/n*unit_vector, 
        and NOT just unit_vector, without the normalization
        this is because without mask there is averaging happening!
        '''

        if input.shape != target.shape:
            raise ValueError("Input and target must have the same shape for the loss to operate as expected.\nDid you forget to squeeze the output?")
        

        if sampling_vector is not None:
            total_L2 = F.mse_loss(input, target, reduction='none') 
            
            if len(target.shape) != 1:
                loss_per_sample = total_L2.sum(dim=-1) # shape = (batch_size,)
            else:
                loss_per_sample = total_L2

            assert len(loss_per_sample.shape) == 1
            sampled_loss = T.dot(loss_per_sample, sampling_vector) # L \dot \omega - where \omega is the sampling vector
            return sampled_loss
        
        # if len(target.shape) != 1:
        #     # used to 
        #     multiplier = input.size(-1)
        # else:
        #     multiplier = 1.
        
        total_L2 =  F.mse_loss(input, target, reduction='none') # shape = (batch_size, num_classes)
        if len(target.shape) != 1:
            loss_per_sample = total_L2.sum(dim=-1) # shape = (batch_size,)
        else:
            loss_per_sample = total_L2
        
        if self.reduction == 'mean':
            return loss_per_sample.mean()
        if self.reduction == 'sum':
            return loss_per_sample.sum()



class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers, output_dim):
        super(MLP, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.output_dim = output_dim

        self.layers = nn.ModuleList()

        self.layers.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(n_layers-1):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        x = x.flatten(1)
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        x = self.layers[-1](x)
        return x

    def __repr__(self):
        return f"MLP({self.input_dim}, {self.hidden_dim}, {self.n_layers}, {self.output_dim})"


class CNN(nn.Module):
    def __init__(self, fc_hidden_dim, output_dim, input_channels):
        super(CNN, self).__init__()
        self.fc_hidden_dim = fc_hidden_dim
        # self.conv1 = nn.Conv2d(3, 64, 3, 1)
        # self.conv2 = nn.Conv2d(64, 64, 3, 1)
        # self.conv3 = nn.Conv2d(64, 128, 3, 1)
        self.convs = nn.Sequential(
                nn.Conv2d(input_channels, 64, 3, 1), # 64*30*30
                nn.ReLU(),
                nn.Conv2d(64, 64, 3, 1), # 64*28*28
                nn.ReLU(),
                nn.MaxPool2d(2, 2), # 64, 14

                nn.Conv2d(64, 128, 3, 1), # 128, 12
                nn.ReLU(),
                nn.MaxPool2d(2, 2), # 128, 6
                nn.AdaptiveAvgPool2d((6, 6))
        )
        self.fcs = nn.Sequential(
                nn.Linear(128*6*6, fc_hidden_dim, bias=True),
                nn.ReLU(),
                nn.Linear(fc_hidden_dim, output_dim, bias=True)
        )
        # self.fc1 = nn.Linear(128*6*6, width, bias=False)
        # self.fc2 = nn.Linear(width, 1, bias=False)
        # self.apply(_weights_init)

    def forward(self, x):
        x = self.convs(x)
        x = rearrange(x, 'b c w h -> b (c w h)')
        x = self.fcs(x)
        return x


class Linear(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers, output_dim, bias=True):
        super(Linear, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.output_dim = output_dim

        self.layers = nn.ModuleList()

        self.layers.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(n_layers-1):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim, bias=bias))
        self.layers.append(nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        x = x.flatten(1)
        for layer in self.layers:
            x = layer(x)
        return x

    def __repr__(self):
        return f"Linear({self.input_dim}, {self.hidden_dim}, {self.n_layers}, {self.output_dim})"


def prepare_net(model_type: str,
                params: dict
                ):
    if model_type == 'linear':
        net = Linear(params['input_dim'], params['hidden_dim'], params['n_layers'], params['output_dim'], params['bias'])
    
    if model_type == 'mlp':
        net = MLP(params['input_dim'], params['hidden_dim'], params['n_layers'], params['output_dim'])
    
    if model_type == 'cnn':
        net = CNN(params['hidden_dim'], params['output_dim'],  params['input_channels'])

    if model_type == 'resnet':
        net = resnet14()

        # Override the default final layer to match the dataset's exact output dimension
        if hasattr(net, 'linear'):
            net.linear = nn.Linear(net.linear.in_features, params['output_dim'])
        elif hasattr(net, 'fc'):
            net.fc = nn.Linear(net.fc.in_features, params['output_dim'])
    
    if model_type == 'resnet_bn':
        raise "Not implemented - you are still using old resnet_bn"
        net = resnet10_bn()

    if model_type == 'vit':
        net = ViT(
            image_size=params['image_size'],
            patch_size=params['patch_size'],
            num_classes=params['output_dim'],
            dim=params['dim'],
            depth=params['depth'],
            heads=params['heads'],
            mlp_dim=params['mlp_dim'],
            channels=params['input_channels']
        )
    if model_type == 'vit_no_normalization':
        net = ViTNoNorm(
            image_size=params['image_size'],
            patch_size=params['patch_size'],
            num_classes=params['output_dim'],
            dim=params['dim'],
            depth=params['depth'],
            heads=params['heads'],
            mlp_dim=params['mlp_dim'],
            channels=params['input_channels']
        )
    if model_type == 'vit_torch':
        net = TorchViT(
            image_size=params['image_size'],
            patch_size=params['patch_size'],
            num_classes=params['output_dim'],
            dim=params['dim'],
            depth=params['depth'],
            heads=params['heads'],
            mlp_dim=params['mlp_dim'],
            channels=params['input_channels']
        )

    return net

def prepare_net_dataset_specific(model_name: str,
                                 dataset: str,
                                 ):
    '''
    Returns the model specific to the procided dataset
    '''
    model_presets = get_model_presets()
    params = model_presets[model_name]['params']
    model_type = model_presets[model_name]['type']

    dataset_presets = get_dataset_presets()
    params['input_dim'] = dataset_presets[dataset]['input_dim']
    params['output_dim'] = dataset_presets[dataset]['output_dim']

    net = prepare_net(model_type, params)

    return net

    

def initialize_mlp(net, scale=None):
    if scale is None:
        scale=1
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            m.weight.data = m.weight.data * scale
            nn.init.zeros_(m.bias)

def initialize_resnet_old(net, scale=0.01):
    for m in net.modules():
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            m.weight.data *= 0.1
        elif isinstance(m, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        
    net.fc.weight.data *= scale

def initialize_resnet(net, scale=None):
    if scale is None:
        scale = 0.01
    for m in net.modules():
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, torch.nn.Linear):
            # torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        
    T.nn.init.normal_(net.linear.weight, std=scale)


def initialize_resnet_bn(net, scale=0.1):
    for m in net.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
    # initialize fc layer
    nn.init.kaiming_normal_(net.fc.weight, mode='fan_out', nonlinearity='relu')
    # self.fc.weight.data.mul_(0.1)
    nn.init.constant_(net.fc.bias, 0)

    # # Zero-initialize the last BN in each residual branch,
    # # so that the residual branch starts with zeros, and each residual block behaves like an identity.
    # # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
    # for m in net.modules():
    #     if isinstance(m, BasicBlock):
    #         pass
    #         nn.init.constant_(m.bn2.weight, 0)

    # custom scale
    net.fc.weight.data *= scale


def initialize_linear(net, scale=None):
    if scale is None:
        scale=1
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            m.weight.data = m.weight.data * scale
            nn.init.zeros_(m.bias)

def initialize_vit(net, scale=None):
    if scale is None:
        return # Use the default initialization if no scale is provided
    for m in net.modules():
        if isinstance(m, nn.Linear):
            # Apply Kaiming Normal initialization
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            # Apply the custom scaling factor
            m.weight.data = m.weight.data * scale
            # Initialize biases to zero
            if m.bias is not None:
                nn.init.zeros_(m.bias)

@contextmanager
def temp_seed(seed):
    '''
    Temporarily sets the seed for the random number generator
    This is a context
    '''
    if seed is None:
        yield
        return
        
    state = T.get_rng_state()
    T.manual_seed(seed)
    if T.cuda.is_available():
        cuda_state = T.cuda.get_rng_state()
        T.cuda.manual_seed(seed)
    
    try:
        yield
    finally:
        T.set_rng_state(state)
        if T.cuda.is_available():
            T.cuda.set_rng_state(cuda_state)


def initialize_net(net, scale=None, seed=None):

    with temp_seed(seed):
        if isinstance(net, Linear):
            initialize_linear(net, scale=scale)
        elif isinstance(net, MLP):
            initialize_mlp(net, scale=scale)    
        elif isinstance(net, ResNet):
            initialize_resnet(net, scale=scale)
        elif isinstance(net, ResNetBN):
            initialize_resnet_bn(net, scale=scale)
        elif isinstance(net, CNN):
            # we don't need to initialize CNN
            if scale is not None:
                raise ValueError("We don't have CNN initialization with scale. Currently only default init is implemented")
            pass
        elif isinstance(net, (ViT, ViTNoNorm, TorchViT)):
            initialize_vit(net, scale=scale)

        else:
            raise ValueError("Unknown net type")


class ScalarRMSprop(Optimizer):
    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-7, bias_correction=False):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"Invalid alpha value: {alpha}")

        defaults = dict(lr=lr, alpha=alpha, eps=eps, bias_correction=bias_correction)
        super(ScalarRMSprop, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            alpha = group['alpha']
            bias_correction = group['bias_correction']

            # Calculate the global squared gradient norm for the group
            # (as defined in the Scalar RMSProp algorithm)
            grad_norm_sq = torch.tensor(0.0, device=self.param_groups[0]['params'][0].device)
            for p in group['params']:
                if p.grad is not None:
                    grad_norm_sq += p.grad.norm() ** 2

            if 'step' not in group:
                group['step'] = 0

            group['step'] += 1
            step = group['step']
            group['grad_norm_sq'] = grad_norm_sq

            # Update the global scalar v for this group
            if 'v' not in group:
                # Initialize v_0 = g_0^2 (squared gradient norm of the first step)
                group['v'] = grad_norm_sq.clone()
            else:
                group['v'] = alpha * group['v'] + (1 - alpha) * grad_norm_sq

            v = group['v']

            if bias_correction:
                # Bias correction step
                v_corrected = v / (1 - alpha ** step)
                # Store bias corrected v in state as requested
                group['v_corrected'] = v_corrected
            else:
                v_corrected = v

            # Apply the update
            denom = v_corrected.sqrt().add_(group['eps'])
            step_size = group['lr'] / denom

            for p in group['params']:
                if p.grad is None:
                    continue
                p.add_(p.grad, alpha=-step_size)

        return loss


class SpecialInitRMSprop(Optimizer):
    """
    Custom RMSprop with v_0 = g_0^2 initialization and optional bias correction.
    Saves both the raw 'v' and 'v_corrected' in the optimizer state per parameter.
    """

    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-7, bias_correction=False):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"Invalid alpha value: {alpha}")

        defaults = dict(lr=lr, alpha=alpha, eps=eps, bias_correction=bias_correction)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            alpha = group['alpha']
            bias_correction = group['bias_correction']
            lr = group['lr']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                # 1. State initialization on the very first step
                if len(state) == 0:
                    state['step'] = 0
                    # Initialize v_0 = g_0^2 directly to prevent step-1 explosion
                    state['v'] = grad.pow(2).clone().detach()

                state['step'] += 1
                step = state['step']

                # 2. Update the moving average (skip step 1 as it's already exactly g_0^2)
                if step > 1:
                    state['v'].mul_(alpha).addcmul_(grad, grad, value=1 - alpha)

                v = state['v']

                # 3. Apply bias correction if requested and save the corrected state
                if bias_correction:
                    v_corrected = v / (1 - alpha ** step)
                    state['v_corrected'] = v_corrected
                else:
                    v_corrected = v

                # 4. Calculate the step and apply it
                denom = v_corrected.sqrt().add_(eps)
                p.addcdiv_(grad, denom, value=-lr)

        return loss


class SpecialInitAdam(Optimizer):
    """
    Custom Adam with standard initialization (v_0 = 0, m_0 = 0).
    Explicitly saves 'v' and 'v_corrected' in the optimizer state
    so measurement scripts can easily extract the preconditioner.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, bias_correction=True):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")

        defaults = dict(lr=lr, betas=betas, eps=eps, bias_correction=bias_correction)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            bias_correction = group['bias_correction']
            lr = group['lr']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                # 1. Standard initialization on the very first step
                if len(state) == 0:
                    state['step'] = 0
                    state['m'] = torch.zeros_like(p)
                    state['v'] = torch.zeros_like(p)

                state['step'] += 1
                step = state['step']

                m = state['m']
                v = state['v']

                # 2. Update the moving averages
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # 3. Apply bias correction if requested and save the states
                if bias_correction:
                    m_hat = m / (1 - beta1 ** step)
                    v_hat = v / (1 - beta2 ** step)

                    # Explicitly save v_corrected
                    state['v_corrected'] = v_hat

                    denom = v_hat.sqrt().add_(eps)
                    p.addcdiv_(m_hat, denom, value=-lr)
                else:
                    # Explicitly save v_corrected (which is just v here)
                    state['v_corrected'] = v

                    denom = v.sqrt().add_(eps)
                    p.addcdiv_(m, denom, value=-lr)

        return loss


def prepare_optimizer(net, lr, momentum, adam, scalar_rmsprop=False, rmsprop=False, rmsprop_epsilon=1e-7, alpha=0.99, bias_correction=False):
    if scalar_rmsprop:
        return ScalarRMSprop(net.parameters(), lr=lr, alpha=alpha, bias_correction=bias_correction)
    if rmsprop:
        return SpecialInitRMSprop(net.parameters(), lr=lr, eps=rmsprop_epsilon, alpha=alpha, bias_correction=bias_correction)
    if adam:
        # Route through our custom Adam instead of T.optim.Adam
        return SpecialInitAdam(net.parameters(), lr=lr, eps=rmsprop_epsilon, betas=(0.9, 0.999), bias_correction=bias_correction)
    if momentum is not None:
        return T.optim.SGD(net.parameters(), lr=lr, momentum=momentum)
    
    return T.optim.SGD(net.parameters(), lr=lr, momentum=0)


def get_path_of_last_net(path: Union[str, Path], not_final=False):
    path = Path(path)
    if path.is_dir():
        files = list(path.glob('*.pt'))
        if 'net_final.pt' in [file.name for file in files]:
            return path / 'net_final.pt'
        if len(files) == 0:
            return None
        files.sort(key=lambda x: x.stat().st_mtime)

        return files[-1]
    else:
        return path