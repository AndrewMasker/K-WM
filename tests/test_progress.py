"""Console progress (kwm/progress.py) and the planner's progress updates (kwm/suites/suites.py: PlanReporter)."""

from __future__ import annotations

import io

from kwm.progress import Progress, fmt_time, stage
from kwm.suites.suites import PlanReporter


def test_fmt_time():
    """Seconds, then minutes:seconds, then hours:minutes:seconds."""
    assert (fmt_time(4.4), fmt_time(185), fmt_time(3723)) == ("4s", "3:05", "1:02:03")


def test_progress_off_a_terminal_is_throttled_but_always_shows_the_end():
    """Redirected output: the first update and the last always print, the ones in between wait ``every`` seconds."""
    out = io.StringIO()                                   # not a terminal
    bar = Progress("[t] CEM", total=100, every=3600, stream=out)
    for done in range(1, 101):
        bar.update(done, f"step {done}")
    bar.finish("ok")
    lines = out.getvalue().splitlines()
    assert len(lines) == 3                                # first update, the 100% update, the final line
    assert "step 1 " in lines[0] and "ETA" in lines[0]
    assert "100%" in lines[1] and "ETA" not in lines[1]   # nothing left to estimate
    assert lines[2].startswith("[t] CEM done in") and lines[2].endswith("| ok")


def test_stage_reports_start_and_duration():
    """Off a terminal, a stage prints when it starts and again with its duration when it ends."""
    out = io.StringIO()
    with stage("[t] loading", stream=out):
        pass
    assert out.getvalue().splitlines() == ["[t] loading ...", "[t] loading: done in 0s"]


def test_plan_reporter_opens_one_line_per_replan(capsys):
    """MPC updates: a CEM line per replan, closed before each replan's summary."""
    rep = PlanReporter("[t] mpc", max_replans=2)
    for r in (1, 2):
        for it in (1, 2):
            for goal in (1, 2):
                rep({"iter": it, "iters": 2, "goal": goal, "goals": 2, "best": 1.0 / it,
                     "prev_cost": None if it == 1 else 1.0, "replan": r})
        rep({"replan_done": r, "solved": r, "newly": 1, "goals": 2})
    rep.close()                                           # nothing left open: prints nothing more
    out = capsys.readouterr().out
    assert out.count("CEM done in") == 2
    assert "[t] mpc replan 1: 1/2 solved (+1 this replan)" in out
    assert "[t] mpc replan 2/2 | CEM" in out
