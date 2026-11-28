"""
Test-Time Batch Normalization Adaptation (BN-adapt) Method Module

Schneider et al. (NeurIPS 2020):
- Fully freezes the model weights and affine parameters.
- Uses no labels and no optimization/gradient step (label-free, gradient-free).
- Updates the BatchNorm layers by computing the current mean and variance over the test batch.
- Registered rule from the proposal for N=1:
  * The variance is frozen at the source value: sigma_blend^2 = sigma_source^2
  * x: per-channel spatial mean of the single sample
  * The mean is blended: mu_blend = lambda * mu_source + (1 - lambda) * x
  * lambda is fixed (a pre-registered value, e.g. 0.9 [VERIFY]).
"""

from typing import Optional
import torch
import torch.nn as nn


class BlendedBatchNorm2d(nn.Module):
    """
    Wrapper BatchNorm layer that, for N=1, blends (blending fallback) using the per-channel
    spatial mean and the frozen source variance.
    For N > 1 it uses the standard BatchNorm2d current-batch statistics.
    """

    def __init__(self, original_bn: nn.BatchNorm2d, blend_lambda: float = 0.9):
        super().__init__()
        self.num_features = original_bn.num_features
        self.eps = original_bn.eps
        self.blend_lambda = blend_lambda

        # Source statistics and affine parameters
        self.register_buffer("running_mean", original_bn.running_mean.clone().detach())
        self.register_buffer("running_var", original_bn.running_var.clone().detach())
        
        if original_bn.weight is not None:
            self.weight = nn.Parameter(original_bn.weight.clone())
        else:
            self.register_parameter("weight", None)

        if original_bn.bias is not None:
            self.bias = nn.Parameter(original_bn.bias.clone())
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        if b == 1:
            # N=1 Blending Fallback:
            # 1. x_c: per-channel spatial mean of the single sample (1, C, 1, 1)
            spatial_mean = x.mean(dim=[2, 3], keepdim=True)
            
            # 2. mu_blend: lambda * mu_source + (1 - lambda) * x_c
            source_mean = self.running_mean.view(1, c, 1, 1)
            mu_blend = self.blend_lambda * source_mean + (1.0 - self.blend_lambda) * spatial_mean

            # 3. sigma_blend^2: the source variance is frozen
            sigma_blend_sq = self.running_var.view(1, c, 1, 1)

            # Normalization
            x_norm = (x - mu_blend) / torch.sqrt(sigma_blend_sq + self.eps)

            # Affine scaling
            if self.weight is not None:
                x_norm = x_norm * self.weight.view(1, c, 1, 1)
            if self.bias is not None:
                x_norm = x_norm + self.bias.view(1, c, 1, 1)
            return x_norm
        else:
            # Standard test-time BN for N > 1: mean and variance of the current batch
            batch_mean = x.mean(dim=[0, 2, 3], keepdim=True)
            batch_var = x.var(dim=[0, 2, 3], unbiased=False, keepdim=True)

            x_norm = (x - batch_mean) / torch.sqrt(batch_var + self.eps)
            if self.weight is not None:
                x_norm = x_norm * self.weight.view(1, c, 1, 1)
            if self.bias is not None:
                x_norm = x_norm + self.bias.view(1, c, 1, 1)
            return x_norm


def convert_to_blended_bn(model: nn.Module, blend_lambda: float = 0.9) -> nn.Module:
    """
    Converts every BatchNorm2d layer in the model into a BlendedBatchNorm2d layer
    that supports N=1 blending.
    """
    for name, module in model.named_children():
        if isinstance(module, nn.BatchNorm2d):
            setattr(model, name, BlendedBatchNorm2d(module, blend_lambda=blend_lambda))
        else:
            convert_to_blended_bn(module, blend_lambda=blend_lambda)
    return model


class BNAdaptAdapter:
    """
    BN-adapt adaptation manager.
    Never takes labels (targets) and never computes gradients.
    """

    def __init__(self, model: nn.Module, blend_lambda: float = 0.9):
        self.model = convert_to_blended_bn(model, blend_lambda=blend_lambda)
        self.model.eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalizes the incoming test batch and produces predictions.
        """
        return self.model(x)

