"""Ridge: a cheap synthetic functional, used only as a fast target in the tests."""

import math
from functools import partial
from typing import Callable

import torch
from jaxtyping import Float
from torch import Tensor

# normalized profiles on the unit cube, minimum 0 (https://www.sfu.ca/~ssurjano)
Profile = Callable[[Float[Tensor, "d"]], Float[Tensor, ""]]


def gramacy_lee(u: Float[Tensor, "1"]) -> Float[Tensor, ""]:
    x = 0.5 + 2.0 * u[0]
    return torch.sin(10 * torch.pi * x) / (2 * x) + (x - 1) ** 4 + 0.869011135


def ackley(u: Float[Tensor, "d"]) -> Float[Tensor, ""]:
    x = -32.768 + 2 * 32.768 * u
    term1 = -20.0 * torch.exp(-0.2 * torch.sqrt(torch.mean(x**2)))
    term2 = -torch.exp(torch.mean(torch.cos(2 * torch.pi * x)))
    return term1 + term2 + 20.0 + math.e


class Ridge:
    """Profile of d random sigmoid-squashed linear functionals b_i + int w_i f."""

    def __init__(
        self,
        profile: Profile,
        d: int,
        n_points: int | None = None,
        max_frequency: int = 4,
        seed: int = 0,
    ):
        self.d = d
        self.k = 1
        self.profile = profile
        self.optimum = 0.0
        self.n_points = n_points
        g = torch.Generator().manual_seed(seed)

        # d random band-limited weights w_i(x) = sum_m c_m cos(2 pi m.x + phi_m)
        modes = self.half_space_modes(d, max_frequency)
        c = torch.randn(d, len(modes), generator=g) / (1 + modes.abs().sum(-1))
        phi = 2 * torch.pi * torch.rand(d, len(modes), generator=g)
        # normalize analytically to ||w_i||_L2 = 1, so both branches share one functional
        is_zero_mode = torch.all(modes == 0, dim=-1)
        power = torch.where(is_zero_mode, torch.cos(phi) ** 2, 0.5) * c**2
        self.c = c / torch.sqrt(power.sum(-1, keepdim=True))
        self.modes, self.phi = modes, phi
        self.b = 2 * torch.rand(d, generator=g) - 1

        if n_points is None:
            # tensor grid, at least Nyquist for the weights, total kept around 4096
            n = max(round(4096 ** (1 / d)), 2 * max_frequency + 1)
            axis = (torch.arange(n) + 0.5) / n
            grid = torch.meshgrid(*[axis] * d, indexing="ij")
            self.x = torch.stack(grid, dim=-1).reshape(-1, d)
        else:
            self.x = torch.rand(n_points, d, generator=g)
        self.w = self.weights_at(self.x)

    @staticmethod
    def half_space_modes(d: int, max_frequency: int) -> Float[Tensor, "m d"]:
        """Frequencies with |m|_1 <= max_frequency, keeping only one of each +-m pair."""
        axis = torch.arange(-max_frequency, max_frequency + 1, dtype=torch.get_default_dtype())
        modes = torch.stack(torch.meshgrid(*[axis] * d, indexing="ij"), dim=-1).reshape(-1, d)
        modes = modes[modes.abs().sum(-1) <= max_frequency]
        leading = modes[torch.arange(len(modes)), torch.argmax((modes != 0).int(), dim=-1)]
        return modes[leading >= 0]

    def weights_at(self, x: Float[Tensor, "n d"]) -> Float[Tensor, "d n"]:
        cosines = torch.cos(2 * torch.pi * torch.einsum("md,nd->mn", self.modes, x)[None] + self.phi[..., None])
        return torch.einsum("im,imn->in", self.c, cosines)

    def __call__(self, f: Callable[[Float[Tensor, "n d"]], Float[Tensor, "n k"]]) -> float:
        """Profile of the quadrature estimates of g_i = b_i + int w_i tanh(f), squashed to [0, 1]."""
        # quadrature points live on the unit box, f on [-1, 1]
        with torch.no_grad():
            fx = torch.tanh(torch.as_tensor(f(2 * self.x - 1))[:, 0])
            g = self.b + torch.mean(self.w * fx, dim=-1)
            return float(self.profile(torch.sigmoid(g)))


RIDGES = dict(
    gramacylee_ridge=partial(Ridge, gramacy_lee, 1),
    ackley_ridge=partial(Ridge, ackley, 2),
)
