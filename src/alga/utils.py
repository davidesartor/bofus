import math

import torch
from jaxtyping import Float
from torch import Tensor

DTYPE = torch.float64


def eps(dtype: torch.dtype) -> float:
    """Machine epsilon of a floating dtype."""
    return torch.finfo(dtype).eps


def tiny(dtype: torch.dtype) -> float:
    """Smallest positive normal number of a floating dtype."""
    return torch.finfo(dtype).tiny


def rescale(
    x: Float[Tensor, "..."],
    low: Float[Tensor, "..."],
    high: Float[Tensor, "..."],
) -> Float[Tensor, "..."]:
    """Map unit-cube points to the box [low, high]."""
    return low + x * (high - low)


def safe_sqrt(x: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """Square root with a zero subgradient wherever x <= 0."""
    positive = x > 0.0
    return torch.where(positive, torch.sqrt(torch.where(positive, x, 1.0)), 0.0)


def latin_hypercube_sample(
    shape: tuple[int, ...],
    generator: torch.Generator | None = None,
) -> Float[Tensor, "..."]:
    """Sample shape[0] unit-cube points, stratified over the flattened trailing dims."""
    n, *rest = shape
    dim = math.prod(rest)
    perm = torch.argsort(torch.rand(dim, n, generator=generator, dtype=DTYPE), dim=-1)
    u = torch.rand(n, dim, generator=generator, dtype=DTYPE)
    return ((perm.T + u) / n).reshape(shape)
