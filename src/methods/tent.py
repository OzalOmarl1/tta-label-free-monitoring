"""
TENT (Test-Time Entropy Minimization) Method Module

Wang et al. (ICLR 2021):
- Freezes the model's convolutional and linear weights.
- Leaves only the affine parameters (gamma, beta) of the BlendedBatchNorm2d layers trainable.
- Minimizes the Shannon entropy (H(p) = -sum p_c log p_c) as the loss function.
- For N=1 it uses a BlendedBatchNorm2d fallback that is EXACTLY IDENTICAL to BN-adapt's.
"""

from typing import Tuple, List
import torch
import torch.nn as nn
import torch.optim as optim

from src.methods.bn_adapt import BlendedBatchNorm2d, convert_to_blended_bn


def configure_tent_model(model: nn.Module, blend_lambda: float = 0.9) -> nn.Module:
    """
    Configures the model for TENT:
    1. Replaces BatchNorm layers with BlendedBatchNorm2d (guarantees an identical N=1 fallback).
    2. Disables gradients for all model parameters.
    3. Enables only the affine parameters (weight/bias) of the BlendedBatchNorm2d layers.
    """
    model = convert_to_blended_bn(model, blend_lambda=blend_lambda)
    model.eval()
    model.requires_grad_(False)

    for m in model.modules():
        if isinstance(m, BlendedBatchNorm2d):
            if m.weight is not None:
                m.weight.requires_grad_(True)
            if m.bias is not None:
                m.bias.requires_grad_(True)

    return model


def collect_tent_params(model: nn.Module) -> Tuple[List[nn.Parameter], List[str]]:
    """
    Collects the parameters TENT optimizes (BN gamma and beta only).
    """
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, BlendedBatchNorm2d):
            for np, p in m.named_parameters():
                if np in ["weight", "bias"] and p.requires_grad:
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    """
    Computes the Shannon entropy of the predicted probabilities:
    H(p) = - sum_{c} p_c * log(p_c)
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    entropy = -torch.sum(probs * log_probs, dim=-1)
    return entropy.mean()


class TentAdapter:
    """
    TENT Test-Time Adaptation Manager
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer = None,
        lr: float = 1e-3,
        steps: int = 1,
        blend_lambda: float = 0.9,
        predict: str = "official",
    ):
        # FIX (AUDIT A5): The original code ALWAYS produced the prediction with a second forward pass
        # after the update. In official Tent the prediction is the output of the forward pass that
        # computes the loss ("official"). The old behavior is available via predict="after_update"
        # (to reproduce Phase 1).
        assert predict in ("official", "after_update")
        self.predict = predict
        self.model = configure_tent_model(model, blend_lambda=blend_lambda)
        self.steps = steps
        
        # If no optimizer is passed in, build one over the TENT BN parameters only
        if optimizer is None:
            params, _ = collect_tent_params(self.model)
            self.optimizer = optim.Adam(params, lr=lr)
        else:
            self.optimizer = optimizer

    def adapt_and_predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Takes 'steps' entropy-minimization steps on the incoming test batch
        and then returns the test prediction.
        """
        outputs = None
        for _ in range(self.steps):
            self.optimizer.zero_grad()
            outputs = self.model(x)
            loss = softmax_entropy(outputs)
            loss.backward()
            self.optimizer.step()

        if self.predict == "after_update":
            with torch.no_grad():
                return self.model(x)
        return outputs.detach()
