"""Ridge: a profile of random linear functionals of f, cheap and with known optimum 0."""

import math
from functools import lru_cache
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


HARTMANN3_ALPHA = torch.tensor([1.0, 1.2, 3.0, 3.2])
HARTMANN3_A = torch.tensor([[3.0, 0.1, 3.0, 0.1], [10.0, 10.0, 10.0, 10.0], [30.0, 35.0, 30.0, 35.0]])
HARTMANN3_P = torch.tensor(
    [[0.3689, 0.4699, 0.1091, 0.0381], [0.1170, 0.4387, 0.8732, 0.5743], [0.2673, 0.7470, 0.5547, 0.8828]]
)


def hartmann3(u: Float[Tensor, "3"]) -> Float[Tensor, ""]:
    inner = torch.sum(HARTMANN3_A.to(u) * (u[:, None] - HARTMANN3_P.to(u)) ** 2, dim=0)
    return -torch.sum(HARTMANN3_ALPHA.to(u) * torch.exp(-inner)) + 3.86278


def rosenbrock(u: Float[Tensor, "d"]) -> Float[Tensor, ""]:
    x = -5.0 + 15.0 * u
    return torch.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)


@lru_cache
def michalewicz_min(d: int, m: float) -> float:
    """Separable, so the minimum is the sum of per-term maxima on a fine grid (as vlse)."""
    x = torch.linspace(0.0, torch.pi, 200_001, dtype=torch.float64)
    i = torch.arange(1, d + 1, dtype=torch.float64)[:, None]
    terms = torch.sin(x) * torch.sin(i * x**2 / torch.pi) ** (2 * m)
    return float(-terms.amax(dim=-1).sum())


def michalewicz(u: Float[Tensor, "d"], m: float = 10.0) -> Float[Tensor, ""]:
    x = torch.pi * u
    i = torch.arange(1, len(u) + 1, dtype=u.dtype)
    terms = torch.sin(x) * torch.sin(i * x**2 / torch.pi) ** (2 * m)
    return -terms.sum() - michalewicz_min(len(u), m)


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
