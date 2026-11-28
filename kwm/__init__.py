"""Knowledge-state (K) world model.

Everything a run uses is built by name from a registry (see ``kwm.registry``),
so swapping a method, a normalization or a loss term is a config change.
"""

from kwm import registry  # noqa: F401

__all__ = ["registry"]
