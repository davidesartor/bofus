"""Projection: L2 distance between f and a fixed profile, cheap and with known optimum 0."""

from typing import Callable

import torch
from jaxtyping import Float
from torch import Tensor

from .ridge import Profile


class Projection:
    """L2 distance between tanh(f) and the profile min-max rescaled to [-1, 1], via quadrature."""

    def __init__(self, profile: Profile, d: int, n_points: int | None = None, seed: int = 0):
        self.d = d
        self.k = 1
        self.profile = profile
        self.optimum = 0.0

        if n_points is None:
            # tensor grid with total kept around 4096
            n = max(round(4096 ** (1 / d)), 2)
            axis = (torch.arange(n) + 0.5) / n
            grid = torch.meshgrid(*[axis] * d, indexing="ij")
            self.x = torch.stack(grid, dim=-1).reshape(-1, d)
        else:
            self.x = torch.rand(n_points, d, generator=torch.Generator().manual_seed(seed))

        # min-max rescale the profile to [-1, 1] over the quadrature points
        y = torch.stack([profile(u) for u in self.x])
        self.shift, self.scale = (y.max() + y.min()) / 2, (y.max() - y.min()) / 2
        self.y = (y - self.shift) / self.scale

    def __call__(self, f: Callable[[Float[Tensor, "n d"]], Float[Tensor, "n k"]]) -> float:
        """Quadrature estimate of ||tanh(f) - profile||_L2 on the unit box."""
        # quadrature points live on the unit box, f on [-1, 1]
        with torch.no_grad():
            fx = torch.tanh(torch.as_tensor(f(2 * self.x - 1))[:, 0])
            return float(torch.sqrt(torch.mean((fx - self.y) ** 2)))
