"""Classical variational problems from physics as benchmark targets, see README.md."""

from .brachistochrone import Brachistochrone
from .newton import Newton2D, NewtonRadial

__all__ = ["Brachistochrone", "Newton2D", "NewtonRadial"]
