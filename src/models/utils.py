import torch
import torch.nn as nn

def count_trainable_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable (requires_grad=True) parameters in a model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
