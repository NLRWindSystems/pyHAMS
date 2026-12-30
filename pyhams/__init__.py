"""Radiation and diffraction of water waves by floating and fixed bodies, with exact derivatives."""
from .mesh import Body, Member
from .solver import Solution, Solver

__version__ = "2.0.0.dev0"
__all__ = ["Body", "Member", "Solution", "Solver"]
