"""Kolmogorov–Arnold layers with fixed knots and trainable edge curves."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def cubic_basis(x: Tensor, knots: Tensor) -> Tensor:
    """Append a basis axis. The knot vector repeats both endpoints four times."""
    t = x.clamp(knots[0], knots[-1]).unsqueeze(-1)
    # Half-open spans except for the final nonempty one, which includes +1.
    spans = (t >= knots[:-1]) & ((t < knots[1:]) | (knots[1:] == knots[-1]))
    basis = (spans & (knots[:-1] < knots[1:])).to(x.dtype)
    for degree in range(1, 4):
        # Cox–de Boor recurrence. Zero-width spans have zero support. Avoid
        # forming NaNs in either pass of autograd, even in unused branches.
        width = knots[degree:] - knots[:-degree]
        fraction = (t - knots[:-degree]) / width.masked_fill(width == 0, 1)
        basis = (fraction * basis)[..., :-1] + ((1 - fraction) * basis)[..., 1:]
    return basis


class SplineLayer(nn.Module):
    """Each destination sums one learned function per source feature."""

    def __init__(self, inputs: int, outputs: int, intervals: int = 8):
        super().__init__()
        if min(inputs, outputs, intervals) < 1:
            raise ValueError("inputs, outputs and intervals must all be positive")
        grid = torch.linspace(-1, 1, intervals + 1)
        self.register_buffer(
            "knots", torch.cat((grid[0].repeat(3), grid, grid[-1].repeat(3)))
        )
        self.controls = nn.Parameter(torch.empty(outputs, inputs, intervals + 3))
        self.scale = nn.Parameter(torch.empty(outputs, inputs))
        nn.init.normal_(self.controls, std=0.03)
        limit = 1 / math.sqrt(inputs)
        nn.init.uniform_(self.scale, -limit, limit)

    def edges(self, x: Tensor) -> Tensor:
        """Return contributions indexed by [sample, destination, source]."""
        if x.ndim != 2 or x.shape[1] != self.scale.shape[1]:
            raise ValueError(f"expected a matrix with {self.scale.shape[1]} features")
        spline = torch.einsum("bik,oik->boi", cubic_basis(x, self.knots), self.controls)
        return spline + F.silu(x).unsqueeze(1) * self.scale

    def forward(self, x: Tensor) -> Tensor:
        return self.edges(x).sum(dim=-1)


def make_kan() -> nn.Sequential:
    return nn.Sequential(SplineLayer(2, 4), SplineLayer(4, 1))
