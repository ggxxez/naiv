"""Write the obvious program. naiv runs a faster algorithm."""
from .core import NaivError
from .engine import Fast, fast

__all__ = ["Fast", "NaivError", "fast"]
