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


def fmt_rate(sec_per_unit: float, unit: str = "it") -> str:
    """Seconds per unit -> "2.3s/it" (when >= 1s) or "4.2it/s" (when faster)."""
    if sec_per_unit <= 0.0:                                 # guard against zero/negative durations
        return f"--{unit}/s"
    if sec_per_unit >= 1.0:
        return f"{sec_per_unit:.1f}s/{unit}"
    return f"{1.0 / sec_per_unit:.1f}{unit}/s"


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
    try:
        yield
    except BaseException:                                   # end the partial TTY line before any traceback prints
        if tty:
            stream.write("\n")
            stream.flush()
        raise
    took = fmt_time(time.time() - t0)
    log(f"done in {took}" if tty else f"{msg}: done in {took}", stream)


class Progress:
    """A status line for ``total`` units of work: done/total, percent, elapsed, EMA ETA and rate.

    Args:
        prefix: printed at the start of every line, e.g. "[viz] open_loop CEM".
        total: units of work, e.g. CEM iterations x goals.
        every: seconds between lines when not on a terminal.
        refresh: seconds between in-place redraws on a terminal.
        stream: output stream (defaults to ``sys.stdout``).
        warmup: ignore the first ``warmup`` completed units when computing the
            ETA rate (e.g. ``warmup=1`` skips ``torch.compile`` warmup on step 1
            and prevents off-by-one ETA jumps when the bar is opened lazily).
            ``elapsed`` still measures from construction time.
        smoothing: exponential moving average weight in ``[0, 1]`` for the step
            rate (``0.3`` matches ``tqdm``: adapts within a few steps if GPU
            clocks throttle mid-run; ``0.0`` falls back to cumulative average).
        unit: short label for one unit of work in the rate suffix (e.g. ``"it"`` or ``"goal"``).
    """

    def __init__(self, prefix: str, total: int, every: float = 10.0, refresh: float = 0.1,
                 stream: TextIO | None = None, warmup: int = 0, smoothing: float = 0.3,
                 unit: str = "it"):
        """Start the clock; nothing is printed until the first ``update``."""
        if not 0.0 <= smoothing <= 1.0:
            raise ValueError(f"smoothing must be in [0, 1], got {smoothing}")
        self.prefix, self.total = prefix, max(int(total), 1)
        self.every, self.refresh = every, refresh
        self.stream = stream or sys.stdout
        self.tty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self.warmup = max(int(warmup), 0)
        self.smoothing = float(smoothing)
        self.unit = unit
        self.t0 = time.time()
        self._warm_done: int | None = None if self.warmup > 0 else 0  # units completed at warmup end
        self._warm_t: float | None = None if self.warmup > 0 else self.t0
        self._prev_done: int | None = self._warm_done                 # last unit count folded into the EMA
        self._prev_t: float | None = self._warm_t                     # timestamp of _prev_done
        self._sec_per_unit: float | None = None                       # EMA seconds per unit (None until first step)
        self.last = 0.0                                               # when the last line was drawn
        self.width = 0                                                # length of the last in-place line, to blank it fully

    def _record_step(self, done: int, now: float) -> None:
        """Advance warmup tracking and fold the latest interval into the EMA step rate."""
        if done <= 0:
            return
        # Wait until warmup units finish; also advance across sibling goals finishing in the same warmup chunk.
        if self.warmup > 0:
            if done < self.warmup:
                return
            if self._warm_done is None:
                self._warm_done = self._prev_done = done
                self._warm_t = self._prev_t = now
                return
            # Keep _warm_t anchored so sub-millisecond updates still accumulate past 1 ms and exit warmup.
            if self._sec_per_unit is None and done > self._warm_done and now - self._warm_t < 1e-3:
                self._warm_done = self._prev_done = done
                return
        if self._prev_done is None or self._prev_t is None:
            return
        d_done = done - self._prev_done
        dt = now - self._prev_t
        # Ignore zero/sub-millisecond gaps (e.g. simultaneous multi-goal batch callbacks) so d_done
        # accumulates across the whole chunk and never drags the EMA toward 0.
        if d_done <= 0 or dt < 1e-3:
            return
        if self.smoothing > 0.0:
            sample = dt / d_done
            self._sec_per_unit = sample if self._sec_per_unit is None else (
                self.smoothing * sample + (1.0 - self.smoothing) * self._sec_per_unit
            )
        self._prev_done, self._prev_t = done, now

    def _rate(self, done: int, now: float) -> float | None:
        """Current estimated seconds per unit, or None while warming up."""
        if done <= 0:
            return None
        if self.smoothing == 0.0:
            if self._warm_done is None or self._warm_t is None or done <= self._warm_done:
                return None
            return (now - self._warm_t) / (done - self._warm_done)
        if self._sec_per_unit is not None:
            return self._sec_per_unit
        # Sub-millisecond first update with warmup=0 (e.g. fast tests): fall back to elapsed/done.
        if self.warmup == 0:
            return (now - self.t0) / done
        return None

    def _eta(self, done: int, now: float) -> tuple[float | None, float | None]:
        """Return ``(eta_seconds, sec_per_unit)``, or ``(None, None)`` while warming up or finished."""
        if done <= 0 or done >= self.total:
            return None, None
        rate = self._rate(done, now)
        if rate is None:
            return None, None
        return rate * (self.total - done), rate

    def _line(self, done: int, text: str, now: float) -> str:
        """The status text: prefix, percent done, the caller's text, then elapsed time, ETA and rate."""
        elapsed = now - self.t0
        eta, rate = self._eta(done, now)
        timing = f"{fmt_time(elapsed)} elapsed"
        if eta is not None:
            timing += f", ETA {fmt_time(eta)}"
            if rate is not None and rate >= 1e-3:   # omit noisy rate on sub-millisecond synthetic ticks
                timing += f" ({fmt_rate(rate, self.unit)})"
        return f"{self.prefix} {100 * done / self.total:3.0f}% | {text} | {timing}"

    def update(self, done: int, text: str = "") -> None:
        """Report ``done`` units finished. Cheap: returns at once unless a redraw is due."""
        now = time.time()
        self._record_step(done, now)         # record before throttling so every step updates warmup & EMA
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
