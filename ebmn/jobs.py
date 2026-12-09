"""Progress reporting and cancelling for long steps (deconvolution, CNN, FIJIDTAcc, training).

Long functions take ``progress(done, total)``. The app passes one that raises :class:`Cancelled`
once the user clicks Cancel, so the work stops at the next step and nothing half-done is saved.
"""

from __future__ import annotations


class Cancelled(Exception):
    """The user cancelled a running step."""


def no_progress(_done: int, _total: int) -> None:
    return None
