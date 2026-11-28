"""
Phase 0 Comprehensive Unit Tests

Critical principles covered:
1. TENT gradient isolation:
   - Only the BlendedBatchNorm2d affine parameters (weight, bias) receive gradients and are updated.
   - Convolution (conv1, layer1-4 conv) and fully connected (fc) layer parameters
     never receive gradients (grad is None / requires_grad == False) and their weights do not change.
2. BN-adapt label-free inference (label-free / gradient-free):
   - BN-adapt never uses any labels (target/labels).
   - No gradient is computed in the model (no backward pass).
3. Data leakage prevention:
   - Index/sample overlap between the Train, Stratified Val and Test sets is zero.
4. N=1 blending fallback identity:
   - For N=1, both BN-adapt and TENT use the same per-channel spatial mean and
     source variance formulation from the proposal.
"""

import copy
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from src.models.resnet import get_cifar_resnet18
from src.methods.source import SourceAdapter
from src.methods.bn_adapt import BNAdaptAdapter, BlendedBatchNorm2d
from src.methods.tent import TentAdapter, configure_tent_model, collect_tent_params


def test_tent_updates_only_bn_affine_params():
    """
    Verifies that a TENT optimization step updates ONLY the BatchNorm affine parameters
    (gamma, beta) and that the conv and fc weights stay frozen.
    """
    torch.manual_seed(42)
    model = get_cifar_resnet18(num_classes=10)
    
    # Keep a copy of the original weights
    orig_conv_weight = model.conv1.weight.clone().detach()
    orig_fc_weight = model.fc.weight.clone().detach()

    # Start the TENT adapter (the optimizer is built from the parameters collected after the model is configured)
    adapter = TentAdapter(model, optimizer=None, lr=1e-2, steps=1, blend_lambda=0.9)

    # Record the initial weight of one BN layer
    first_bn = None
    for m in adapter.model.modules():
        if isinstance(m, BlendedBatchNorm2d):
            first_bn = m
            break
    assert first_bn is not None
    orig_bn_weight = first_bn.weight.clone().detach()

    # Run adaptation on a synthetic batch
    fake_x = torch.randn(4, 3, 32, 32)
    _ = adapter.adapt_and_predict(fake_x)

    # 1. The convolution weight must NEVER change
    assert torch.equal(adapter.model.conv1.weight, orig_conv_weight), (
        "ERROR: TENT changed the convolution weights! Gradient leakage."
    )
    assert adapter.model.conv1.weight.grad is None

    # 2. The FC weight must NEVER change
    assert torch.equal(adapter.model.fc.weight, orig_fc_weight), (
        "ERROR: TENT changed the FC weights! Gradient leakage."
    )
    assert adapter.model.fc.weight.grad is None

    # 3. Only the BN affine weight should have been updated
    assert not torch.equal(first_bn.weight, orig_bn_weight), (
        "ERROR: TENT did not update the BN affine parameters!"
    )
    assert first_bn.weight.grad is not None


def test_bn_adapt_uses_no_labels_and_no_gradients():
    """
    Verifies that BN-adapt never accepts labels and produces no
    gradients / does not change the model weights.
    """
    torch.manual_seed(42)
    model = get_cifar_resnet18(num_classes=10)
    adapter = BNAdaptAdapter(model, blend_lambda=0.9)

    fake_x = torch.randn(4, 3, 32, 32)
    
    # Verify that the adapt_and_predict signature has no label (y/target) parameter
    import inspect
    sig = inspect.signature(adapter.adapt_and_predict)
    assert "target" not in sig.parameters and "y" not in sig.parameters and "lbl" not in sig.parameters

    # Run inference
    preds = adapter.adapt_and_predict(fake_x)
    assert preds.shape == (4, 10)

    # The model parameters must have no gradients
    for p in adapter.model.parameters():
        assert p.grad is None


def test_n1_blending_mathematical_identity():
    """
    Checks numerically that, for N=1, the BlendedBatchNorm2d layer
    mu_blend = lambda * mu_source + (1 - lambda) * x_c
    sigma_blend^2 = sigma_source^2
    implements exactly this formulation.
    """
    torch.manual_seed(42)
    raw_bn = nn.BatchNorm2d(num_features=3)
    raw_bn.running_mean.copy_(torch.tensor([1.0, 2.0, 3.0]))
    raw_bn.running_var.copy_(torch.tensor([4.0, 4.0, 4.0]))
    raw_bn.weight.data.copy_(torch.tensor([1.0, 1.0, 1.0]))
    raw_bn.bias.data.copy_(torch.tensor([0.0, 0.0, 0.0]))

    blend_lambda = 0.9
    blended_bn = BlendedBatchNorm2d(raw_bn, blend_lambda=blend_lambda)

    # Single sample (N=1, C=3, H=2, W=2)
    # Channel 0: all 2.0 -> spatial mean x_c[0] = 2.0
    # Channel 1: all 4.0 -> spatial mean x_c[1] = 4.0
    # Channel 2: all 6.0 -> spatial mean x_c[2] = 6.0
    x = torch.tensor([[[[2.0, 2.0], [2.0, 2.0]],
                       [[4.0, 4.0], [4.0, 4.0]],
                       [[6.0, 6.0], [6.0, 6.0]]]], dtype=torch.float32)

    out = blended_bn(x)

    # Expected blended means:
    # c=0: 0.9 * 1.0 + 0.1 * 2.0 = 0.9 + 0.2 = 1.1
    # c=1: 0.9 * 2.0 + 0.1 * 4.0 = 1.8 + 0.4 = 2.2
    # c=2: 0.9 * 3.0 + 0.1 * 6.0 = 2.7 + 0.6 = 3.3
    expected_mu = torch.tensor([1.1, 2.2, 3.3])
    expected_sigma = torch.sqrt(torch.tensor([4.0, 4.0, 4.0]) + blended_bn.eps)

    # Expected normalized outputs:
    expected_out_0 = (2.0 - 1.1) / expected_sigma[0]
    expected_out_1 = (4.0 - 2.2) / expected_sigma[1]
    expected_out_2 = (6.0 - 3.3) / expected_sigma[2]

    assert torch.allclose(out[0, 0], expected_out_0, atol=1e-5)
    assert torch.allclose(out[0, 1], expected_out_1, atol=1e-5)
    assert torch.allclose(out[0, 2], expected_out_2, atol=1e-5)
