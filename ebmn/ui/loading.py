"""A small "Loading…" window with what is happening now, for the waits you can see coming (starting the app,
opening the review, reading a big image).

    with Loading("Opening the review…"):
        ...
        loading.step("Checking cells", k, n)   # anywhere below, also in other modules; does nothing outside

It shows only when the wait lasts (``after`` seconds, unless ``now``), never asks anything and cannot be
cancelled, so it can't leave the app half done. Every update lets Qt draw, so the app doesn't look frozen.
"""

from __future__ import annotations

import time

_current: list[Loading] = []


def _draw():
    """Let Qt draw (the window, the app not looking frozen) but not take clicks or keys meanwhile, so nothing
    can start halfway through what is loading."""
    from qtpy.QtCore import QEventLoop
    from qtpy.QtWidgets import QApplication

    if QApplication.instance() is not None:
        QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)


def busy() -> bool:
    return bool(_current)


def step(text: str | None = None, k: int | None = None, n: int | None = None):
    """Update the open loading window, if there is one (a no-op otherwise)."""
    if _current:
        _current[-1].step(text, k, n)


class Loading:
    def __init__(self, title: str, now: bool = False, after: float = 0.4, parent=None):
        self.title, self.after, self.parent = title, after, parent
        self.t0 = time.monotonic()
        self.dlg = None
        self._text = title
        if now:
            self._show()

    def _show(self):
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QApplication, QProgressDialog

        if QApplication.instance() is None:
            return
        d = QProgressDialog(self._text, None, 0, 0, self.parent)
        d.setWindowTitle("ebmn: loading")
        d.setCancelButton(None)
        d.setMinimumDuration(0)
        d.setMinimumWidth(420)
        d.setAutoClose(False)
        d.setAutoReset(False)
        d.setWindowModality(Qt.NonModal)
        d.show()
        self.dlg = d
        _draw()

    def step(self, text: str | None = None, k: int | None = None, n: int | None = None):

        if text:
            self._text = f"{self.title}\n{text}" + (f" ({k} of {n})" if k is not None and n else "")
        if self.dlg is None and time.monotonic() - self.t0 >= self.after:
            self._show()
        if self.dlg is not None:
            try:
                self.dlg.setLabelText(self._text)
                if n:
                    self.dlg.setMaximum(int(n))
                    self.dlg.setValue(min(int(k or 0), int(n)))
            except RuntimeError:  # closed under us
                self.dlg = None
        _draw()

    def close(self):
        if self.dlg is not None:
            try:
                self.dlg.close()
                self.dlg.deleteLater()
            except RuntimeError:
                pass
            self.dlg = None

    def __enter__(self):
        _current.append(self)
        return self

    def __exit__(self, *exc):
        if self in _current:
            _current.remove(self)
        self.close()
        return False


def while_(title: str):
    """Decorator: a loading window around the call when it takes a while (inside another one: a new line in it)."""
    import functools

    def wrap(fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            if _current:
                step(title)
                return fn(*args, **kwargs)
            with Loading(title):
                return fn(*args, **kwargs)

        return run

    return wrap


def starting_app():
    """The Qt application, made before napari is imported so the loading window shows at once. napari uses
    it (it takes the one that exists)."""
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        import sys

        app = QApplication(sys.argv[:1])
        app.setApplicationName("napari")
    return app
