"""Console progress for long runs: timed stages and a live status line with an ETA.

Nothing here touches the GPU. Callers pass in numbers they already have as
Python floats (CEM already calls ``.item()`` on each goal's best cost), so
printing adds no device syncs and nothing measurable to a run.

On a terminal the status line rewrites itself in place, at most ``refresh``
times a second. When stdout is redirected (a log file, ``nohup``, a test) it
prints a fresh line at most every ``every`` seconds instead, plus a final
line, so logs stay short.

Example::

    with stage("[plan] replaying 50 goal segments"):
        ...                                   # prints "... done in 2.1s" at the end
    bar = Progress("[plan] open_loop CEM", total=30 * 50)
    for ...:
        bar.update(done, "iter 7/30 goal 12/50 | cost 0.412")
    bar.finish("30 iterations")
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from typing import Iterator, TextIO


def fmt_time(seconds: float) -> str:
    """Seconds -> "42s", "3:05" or "1:02:03"."""
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def log(msg: str, stream: TextIO | None = None) -> None:
    """Print one line and flush, so it shows up at once even when stdout is a pipe."""
    print(msg, file=stream or sys.stdout, flush=True)


@contextmanager
def stage(msg: str, stream: TextIO | None = None) -> Iterator[None]:
    """Print ``msg`` when a stage starts and how long it took when it ends.

    On a terminal both go on one line ("msg ... done in 2s"); otherwise the
    start and the end are separate lines, so a long stage is visible in a log
    while it runs.
    """
    stream = stream or sys.stdout
    tty = hasattr(stream, "isatty") and stream.isatty()
    if tty:
        stream.write(f"{msg} ... ")
        stream.flush()
    else:
        log(f"{msg} ...", stream)
    t0 = time.time()
    yield
    took = fmt_time(time.time() - t0)
    log(f"done in {took}" if tty else f"{msg}: done in {took}", stream)


class Progress:
    """A status line for ``total`` units of work: done/total, percent, elapsed and ETA.

    Args:
        prefix: printed at the start of every line, e.g. "[viz] open_loop CEM".
        total: units of work, e.g. CEM iterations x goals.
        every: seconds between lines when not on a terminal.
        refresh: seconds between in-place redraws on a terminal.
    """

    def __init__(self, prefix: str, total: int, every: float = 10.0, refresh: float = 0.1,
                 stream: TextIO | None = None, warmup: int = 0):
        """Start the clock; nothing is printed until the first ``update``.

        ``warmup``: ignore the first ``warmup`` completed units when computing
        the ETA rate (e.g. ``warmup=1`` skips ``torch.compile`` warmup on step 1
        and prevents off-by-one ETA jumps when the bar is opened lazily).
        ``elapsed`` still measures from construction time.
        """
        self.prefix, self.total = prefix, max(int(total), 1)
        self.every, self.refresh = every, refresh
        self.stream = stream or sys.stdout
        self.tty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self.warmup = max(int(warmup), 0)
        self.t0 = time.time()
        self._warm_done: int | None = None   # completed units at the end of warmup
        self._warm_t: float | None = None    # timestamp at the end of warmup
        self.last = 0.0                      # when the last line was drawn
        self.width = 0                       # length of the last in-place line, to blank it fully

    def _record_warmup(self, done: int, now: float) -> None:
        """Capture the steady-state clock once ``warmup`` units have completed."""
        if self.warmup <= 0 or done < self.warmup:
            return
        # Also advance if multiple goals completed at the exact same timestamp inside the warmup batch.
        if self._warm_done is None or (done > self._warm_done and now - self._warm_t < 1e-3):
            self._warm_done, self._warm_t = done, now

    def _eta(self, done: int, now: float) -> float | None:
        """Estimated remaining seconds, or None while warming up or finished."""
        if done <= 0 or done >= self.total:
            return None
        if self.warmup > 0:
            if self._warm_done is None or done <= self._warm_done:
                return None
            return (now - self._warm_t) / (done - self._warm_done) * (self.total - done)
        return (now - self.t0) / done * (self.total - done)

    def _line(self, done: int, text: str, now: float) -> str:
        """The status text: prefix, percent done, the caller's text, then elapsed time and ETA."""
        elapsed = now - self.t0
        eta = self._eta(done, now)
        timing = f"{fmt_time(elapsed)} elapsed" + (f", ETA {fmt_time(eta)}" if eta is not None else "")
        return f"{self.prefix} {100 * done / self.total:3.0f}% | {text} | {timing}"

    def update(self, done: int, text: str = "") -> None:
        """Report ``done`` units finished. Cheap: returns at once unless a redraw is due."""
        now = time.time()
        self._record_warmup(done, now)       # record before throttling so warmup end time is exact
        if now - self.last < (self.refresh if self.tty else self.every) and done < self.total:
            return
        self.last = now
        line = self._line(done, text, now)
        if self.tty:     # rewrite the same terminal line
            self.stream.write("\r" + line.ljust(self.width))
            self.stream.flush()
            self.width = len(line)
        else:
            log(line, self.stream)

    def finish(self, text: str = "") -> None:
        """Print the final line (on a terminal, end the in-place line) with the total time."""
        line = f"{self.prefix} done in {fmt_time(time.time() - self.t0)}" + (f" | {text}" if text else "")
        if self.tty:
            self.stream.write("\r" + line.ljust(self.width) + "\n")
            self.stream.flush()
        else:
            log(line, self.stream)
