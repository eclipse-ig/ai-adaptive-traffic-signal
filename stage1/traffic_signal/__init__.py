"""Adaptive traffic signal controller — stage 1.

Perception-free: demand arrives through a DemandSource, signal state leaves
through a SignalOutput. Nothing here imports the camera or the model, which is
what lets the whole controller be built and demonstrated before detection works.

See ALGORITHM.md in the project root for the formulas and variable reference.
"""

__version__ = "1.0.0"
