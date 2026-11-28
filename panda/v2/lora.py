"""LoRA layers of pimm's ``LoRAAdapter`` exports, for inference.

A fine-tuned export keeps the pretrained ``weight`` and ``bias`` of each adapted ``nn.Linear`` and adds a low-rank
update, ``lora_A`` (rank, in) and ``lora_B`` (out, rank): y = W x + b + (alpha / rank) (x A^T) B^T, computed in the
order of pimm's ``LoRALinear`` so the outputs match it exactly. ``lora_disabled(model)`` turns the updates off.
"""

from contextlib import contextmanager

import torch
import torch.nn as nn


class LoRALinear(nn.Linear):
    def __init__(self, in_features, out_features, bias, rank, alpha):
        super().__init__(in_features, out_features, bias=bias)
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.enabled = True

    def forward(self, x):
        out = super().forward(x)
        if not self.enabled:
            return out
        return out + x @ self.lora_A.t() @ self.lora_B.t() * self.scaling

    def extra_repr(self):
        return f"{super().extra_repr()}, rank={self.lora_A.shape[0]}, scaling={self.scaling:.3g}"


def add_lora(model, rank, alpha, target_modules):
    """Replace each ``nn.Linear`` of ``model`` whose name is, or ends with ``.`` and, an entry of ``target_modules``
    with a LoRALinear, as ``LoRAAdapter`` does."""
    names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and any(name == t or name.endswith("." + t) for t in target_modules)
    ]
    if target_modules and not names:
        raise ValueError(f"no nn.Linear of the model matches target_modules={target_modules}")
    for name in names:
        parent, _, child = name.rpartition(".")
        parent = model.get_submodule(parent)
        base = getattr(parent, child)
        setattr(parent, child, LoRALinear(base.in_features, base.out_features, base.bias is not None, rank, alpha))
    return model


@contextmanager
def lora_disabled(model):
    """Run ``model`` without its LoRA updates: the base weights alone."""
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in layers:
        m.enabled = False
    try:
        yield model
    finally:
        for m in layers:
            m.enabled = True
