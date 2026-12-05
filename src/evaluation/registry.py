from typing import Callable, Protocol

from jaxtyping import Key

from .oracle import Oracle
from .problem import Problem


class Method(Protocol):
    def __call__(self, key: Key, oracle: Oracle, problem: Problem, **hparams) -> None: ...


METHODS: dict[str, Method] = {}


def register(name: str) -> Callable[[Method], Method]:
    """Register a method under a unique name, used by scripts/evaluate.py --method."""

    def decorator(fn: Method) -> Method:
        if name in METHODS:
            raise ValueError(f"method {name!r} is already registered")
        METHODS[name] = fn
        return fn

    return decorator


def get_method(name: str) -> Method:
    import baselines  # noqa: F401  (registers every baseline on import)
    import methods  # noqa: F401  (registers our methods on import)

    return METHODS[name]
