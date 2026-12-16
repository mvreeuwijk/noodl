"""Shared small helpers for constitutive-law modules."""

from __future__ import annotations

import torch

Tensor = torch.Tensor


def _f64(value) -> Tensor:
    """A Python number or sequence as float64 (never the float32 default); a tensor keeps
    its own dtype."""
    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(value, dtype=torch.float64)
