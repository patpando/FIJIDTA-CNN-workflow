"""ebmn: analysis framework for extranuclear DNA bodies.

Covers Tetrahymena chromatin extrusion bodies (EBs) and mammalian micronuclei (MN)
with one pipeline: detect (CNN) -> review -> measure (FIJIDTAcc) -> segment (U-Net) -> stats.
Stages exchange data through the points/results CSV format defined in ``ebmn.io``.
"""

__version__ = "0.1.0"
