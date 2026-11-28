"""
Source Model (No-Adaptation) Method Module

This method applies the original model trained on the source domain directly
to the test data, with no adaptation, statistics update or parameter
modification (baseline).
"""

import torch
import torch.nn as nn


class SourceAdapter:
    """
    Source Model (No-Adaptation) Inference Manager
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Runs a plain forward pass with the frozen source model.
        """
        return self.model(x)

