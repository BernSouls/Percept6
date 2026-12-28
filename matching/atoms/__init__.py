"""Percept6 Learned Atoms (spec v11.0).

Invariant: this package is DISABLED by default.  ``learned_atoms``
stays False until the frozen build sequence (Prompts 2-6) wires it
in behind explicit gates; the v2 pipeline is untouched and remains
golden-pinned (tests/fixtures/v2_golden.json).
"""

learned_atoms = False

__all__ = ["learned_atoms"]
