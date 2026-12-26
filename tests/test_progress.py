"""Console progress (kwm/progress.py) and the planner's progress updates (kwm/suites/common.py: PlanReporter)."""

from __future__ import annotations

import io

from kwm.progress import Progress, fmt_rate, fmt_time, stage
from kwm.suites.common import PlanReporter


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


def test_progress_warmup_skips_compile_spike_in_eta(monkeypatch):
    """warmup=1 hides ETA on unit 1 and estimates steady-state ETA from (done - 1) afterward."""
    now = [100.0]
    monkeypatch.setattr("kwm.progress.time.time", lambda: now[0])
    out = io.StringIO()
    bar = Progress("[t] CEM", total=10, every=0.0, stream=out, warmup=1)

    now[0] = 120.0                                        # unit 1 took 20s (e.g. torch.compile warmup)
    bar.update(1, "it 1/10")
    now[0] = 122.0                                        # unit 2 took 2s steady-state -> 8 left * 2s = 16s
    bar.update(2, "it 2/10")
    now[0] = 124.0                                        # unit 3 took 2s steady-state -> 7 left * 2s = 14s
    bar.update(3, "it 3/10")

    lines = out.getvalue().splitlines()
    assert "20s elapsed" in lines[0] and "ETA" not in lines[0]   # warmup unit: elapsed only, no skewed ETA
    assert "22s elapsed, ETA 16s" in lines[1]                    # (122 - 120) / (2 - 1) * (10 - 2) = 16s
    assert "24s elapsed, ETA 14s" in lines[2]                    # (124 - 120) / (3 - 1) * (10 - 3) = 14s


def test_progress_warmup_advances_across_simultaneous_batch_goals(monkeypatch):
    """When several goals finish together inside the warmup batch, ETA waits for the next batch."""
    now = [10.0]
    monkeypatch.setattr("kwm.progress.time.time", lambda: now[0])
    out = io.StringIO()
    bar = Progress("[t] CEM", total=8, every=0.0, stream=out, warmup=1)

    now[0] = 30.0                                         # goals 1 and 2 finish together after 20s warmup
    bar.update(1, "goal 1")
    bar.update(2, "goal 2")                               # same timestamp -> still part of the warmup chunk
    now[0] = 32.0                                         # goal 3 takes 2s -> 5 left * 2s = 10s
    bar.update(3, "goal 3")

    lines = out.getvalue().splitlines()
    assert "ETA" not in lines[0] and "ETA" not in lines[1]
    assert "22s elapsed, ETA 10s" in lines[2]


def test_plan_reporter_start_event_warms_first_plan_only(monkeypatch, capsys):
    """PlanReporter skips unit 1 in ETA on plan 1 (compile warmup) and includes it on later replans."""
    now = [100.0]
    monkeypatch.setattr("kwm.progress.time.time", lambda: now[0])
    rep = PlanReporter("[t] mpc", max_replans=2)

    # Replan 1: start event opens bar with warmup=1, so unit 1 omits ETA and unit 2 uses steady-state rate.
    rep({"start": True, "iters": 2, "goals": 2, "replan": 1})
    assert rep.bar is not None and rep.bar.warmup == 1
    rep.bar.every = 0.0                                   # print every update for inspection
    now[0] = 120.0                                        # 20s compile warmup on goal 1
    rep({"iter": 1, "iters": 2, "goal": 1, "goals": 2, "best": 1.0, "prev_cost": None, "replan": 1})
    now[0] = 123.0                                        # 3s steady-state on goal 2 -> 2 left * 3s = 6s
    rep({"iter": 1, "iters": 2, "goal": 2, "goals": 2, "best": 0.9, "prev_cost": None, "replan": 1})
    rep({"replan_done": 1, "solved": 1, "newly": 1, "goals": 2})

    # Replan 2: already compiled, so start event opens bar with warmup=0 and unit 1 already shows exact ETA.
    now[0] = 200.0
    rep({"start": True, "iters": 2, "goals": 2, "replan": 2})
    assert rep.bar is not None and rep.bar.warmup == 0
    rep.bar.every = 0.0
    now[0] = 203.0                                        # 3s on goal 1 -> 3 left * 3s = 9s
    rep({"iter": 1, "iters": 2, "goal": 1, "goals": 2, "best": 0.8, "prev_cost": None, "replan": 2})
    rep.close()

    lines = [line for line in capsys.readouterr().out.splitlines() if "CEM " in line]
    assert "20s elapsed" in lines[0] and "ETA" not in lines[0]
    assert "23s elapsed, ETA 6s (3.0s/goal)" in lines[1]
    assert "3s elapsed, ETA 9s (3.0s/goal)" in lines[3]   # lines[2] is replan 1's "CEM done in ..."


def test_fmt_rate():
    """Slow rates display as s/unit; sub-second rates display as unit/s."""
    assert fmt_rate(2.34, "it") == "2.3s/it"
    assert fmt_rate(1.0, "goal") == "1.0s/goal"
    assert fmt_rate(0.25, "it") == "4.0it/s"


def test_progress_ema_adapts_quickly_when_steps_slow_down(monkeypatch):
    """When GPU clocks throttle mid-run, EMA ETA tracks the slower recent rate instead of lagging on early speed."""
    now = [0.0]
    monkeypatch.setattr("kwm.progress.time.time", lambda: now[0])
    out = io.StringIO()
    bar = Progress("[t] CEM", total=30, every=0.0, stream=out, warmup=1, smoothing=0.3)

    now[0] = 20.0                                         # unit 1: 20s compile warmup
    bar.update(1, "it 1/30")
    for done in range(2, 5):                              # units 2..4: fast boost (1.5s/it)
        now[0] += 1.5
        bar.update(done, f"it {done}/30")
    # Units 5..14: GPU throttles 4x to 6.0s/it; EMA should converge close to 6.0s/it (true remaining = 16 * 6 = 96s).
    for done in range(5, 15):
        now[0] += 6.0
        bar.update(done, f"it {done}/30")

    lines = out.getvalue().splitlines()
    assert "ETA 42s (1.5s/it)" in lines[1]                # unit 2: 1.5 * 28 = 42s
    assert "5.9s/it" in lines[-1]                         # EMA converged from 1.5s -> 5.9s within 10 steps
    assert "ETA 1:34" in lines[-1]                        # ~94s vs true 96s (cumulative avg would be ~77s)


def test_progress_ema_handles_simultaneous_multi_goal_chunks_after_warmup(monkeypatch):
    """Simultaneous callbacks inside a multi-goal batch accumulate cleanly instead of dragging EMA to 0."""
    now = [0.0]
    monkeypatch.setattr("kwm.progress.time.time", lambda: now[0])
    out = io.StringIO()
    bar = Progress("[t] CEM", total=20, every=0.0, stream=out, warmup=1, smoothing=0.5, unit="goal")

    now[0] = 10.0                                         # warmup chunk: goals 1..4
    for g in range(1, 5):
        bar.update(g, f"goal {g}")
    now[0] = 12.0                                         # chunk 2: goals 5..8 in 2s (0.5s/goal)
    for g in range(5, 9):
        bar.update(g, f"goal {g}")
    now[0] = 14.0                                         # chunk 3: goals 9..12 in 2s -> d_done=4, dt=2s -> 0.5s/goal
    for g in range(9, 13):
        bar.update(g, f"goal {g}")
    now[0] = 16.0                                         # chunk 4: goals 13..16 in 2s -> d_done=4, dt=2s -> 0.5s/goal
    for g in range(13, 17):
        bar.update(g, f"goal {g}")

    # Rate should converge toward 0.5s/goal (2.0goal/s), never dragged near 0s by microsecond sibling ticks.
    assert bar._sec_per_unit is not None
    assert 0.5 <= bar._sec_per_unit <= 1.0


def test_progress_smoothing_zero_uses_cumulative_average(monkeypatch):
    """smoothing=0.0 disables EMA and uses the all-time post-warmup cumulative average."""
    now = [0.0]
    monkeypatch.setattr("kwm.progress.time.time", lambda: now[0])
    out = io.StringIO()
    bar = Progress("[t] CEM", total=10, every=0.0, stream=out, warmup=1, smoothing=0.0)

    now[0] = 10.0
    bar.update(1, "it 1")
    now[0] = 12.0                                         # unit 2: 2s
    bar.update(2, "it 2")
    now[0] = 18.0                                         # unit 3: 6s -> cumulative avg = 8 / 2 = 4s/it -> 7 * 4 = 28s
    bar.update(3, "it 3")

    lines = out.getvalue().splitlines()
    assert "ETA 28s (4.0s/it)" in lines[2]


def test_fmt_rate_guards_zero_and_stage_finishes_tty_line_on_error():
    """fmt_rate never divides by zero on <= 0 durations, and stage() ends a partial TTY line on exception."""
    import pytest

    assert fmt_rate(0.0, "it") == "--it/s"
    assert fmt_rate(-0.5, "goal") == "--goal/s"

    class FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    buf = FakeTTY()
    with pytest.raises(RuntimeError, match="boom"):
        with stage("[t] work", stream=buf):
            raise RuntimeError("boom")
    assert buf.getvalue() == "[t] work ... \n"


def test_progress_fast_sub_ms_ticks_exit_warmup_and_show_eta(monkeypatch):
    """Consecutive < 1 ms ticks after warmup accumulate elapsed time instead of resetting _warm_t forever."""
    now = [10.0]
    monkeypatch.setattr("kwm.progress.time.time", lambda: now[0])
    out = io.StringIO()
    bar = Progress("[t] fast", total=20, every=0.0, stream=out, warmup=1)

    for done in range(1, 10):                             # 0.4 ms per tick -> crosses 1 ms by tick 4
        now[0] += 0.0004
        bar.update(done, f"step {done}")

    assert bar._sec_per_unit is not None and bar._sec_per_unit > 0.0
    assert "ETA" in out.getvalue().splitlines()[-1]


def test_plan_reporter_excludes_early_stop_sim_pause_from_plan_seconds(monkeypatch):
    """record_early_stop_pause keeps simulator early-stop checks out of CEM iter_seconds and plan_seconds."""
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from kwm.models.dino_wm.config import CEMConfig
    from kwm.suites.common import summarize_plan_timing

    now = [100.0]
    monkeypatch.setattr("kwm.suites.common.time.perf_counter", lambda: now[0])
    rep = PlanReporter("[t] open_loop")
    rep({"start": True, "iters": 2, "goals": 1})
    now[0] += 1.0                                         # iter 1: 1.0s pure CEM
    rep({"iter": 1, "iters": 2, "goal": 1, "goals": 1, "best": 0.5, "prev_cost": None})
    now[0] += 5.0                                         # 5.0s simulator early_stop check (returns False)
    rep.record_early_stop_pause(5.0)
    now[0] += 1.0                                         # iter 2: 1.0s pure CEM
    rep({"iter": 2, "iters": 2, "goal": 1, "goals": 1, "best": 0.2, "prev_cost": 0.5})
    rep.close()

    runner = SimpleNamespace(
        actions=np.zeros((1, 5, 2)), sim_seconds=0.5, early_stop_sim_seconds=5.0,
        sim_calls=2, sim_env_steps_replayed=10,
    )
    _, timing = summarize_plan_timing("open_loop", 7.6, rep, runner, 1, 1, CEMConfig(opt_steps=2), 5, 5)
    assert rep.plans[0]["iter_seconds"] == pytest.approx([1.0, 1.0], abs=1e-6)
    assert timing["plan_seconds"] == pytest.approx(2.0, abs=1e-6)
    assert timing["overhead_seconds"] == pytest.approx(0.1, abs=1e-6)


