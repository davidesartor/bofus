import math

import numpy as np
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


def as_tensor(v) -> Tensor:
    """A float, sequence or tensor as a DTYPE tensor."""
    return torch.as_tensor(v, dtype=DTYPE)


def seeded(*entropy: int) -> torch.Generator:
    """A torch generator seeded from a numpy SeedSequence of the given entropy."""
    seed = int(np.random.SeedSequence(list(entropy)).generate_state(1)[0])
    return torch.Generator().manual_seed(seed)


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
    root = torch.sqrt(torch.where(positive, x, 1.0))
    return torch.where(positive, root, 0.0)


def sobol_sample(
    shape: tuple[int, ...],
    generator: torch.Generator | None = None,
) -> Float[Tensor, "..."]:
    """Sample shape[0] scrambled Sobol points of the unit cube over the flattened trailing dims."""
    n, *rest = shape
    seed = int(torch.randint(torch.iinfo(torch.int64).max, (), generator=generator))
    engine = torch.quasirandom.SobolEngine(math.prod(rest), scramble=True, seed=seed)
    return engine.draw(n, dtype=DTYPE).reshape(shape)
