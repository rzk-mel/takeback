from __future__ import annotations

import asyncio
import contextvars
import os
import signal
import stat
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from takeback import (
    Call,
    Deferred,
    NotInRunError,
    RollbackIncompleteError,
    RunClosedError,
    RunStatus,
    StepStatus,
    Takeback,
    TakebackError,
)
from takeback.cli import main


@pytest.fixture
def undo(tmp_path: Path) -> Iterator[Takeback]:
    instance = Takeback(tmp_path / "j.db", backoff=0.001, drain_timeout=2)
    yield instance
    instance.close()


@pytest.fixture
def log() -> list[str]:
    return []


def status(undo: Takeback, run_id: str) -> RunStatus:
    info = undo.journal.get_run(run_id)
    assert info is not None
    return info.status


def test_commit_keeps_everything(undo: Takeback, log: list[str]) -> None:
    @undo.tool(compensate=lambda c: log.append("undo"))
    def act(x: int) -> int:
        return x + 1

    with undo.run("r") as run:
        assert act(1) == 2
    assert log == []
    assert run.report is None
    assert status(undo, "r") is RunStatus.COMMITTED


def test_rollback_newest_first_with_results(undo: Takeback, log: list[str]) -> None:
    @undo.tool(compensate=lambda c: log.append(f"undo {c.args} {c.kwargs} {c.result}"))
    def act(x: int, *, y: int = 0) -> dict[str, int]:
        return {"id": x}

    with pytest.raises(KeyError), undo.run("r") as run:
        act(1)
        act(2, y=5)
        raise KeyError("x")
    assert log == ["undo (2,) {'y': 5} {'id': 2}", "undo (1,) {} {'id': 1}"]
    assert run.report
    assert run.report.complete
    assert status(undo, "r") is RunStatus.ROLLED_BACK


def test_deferred_runs_last_and_only_on_success(undo: Takeback, log: list[str]) -> None:
    @undo.tool(defer=True)
    def email(to: str) -> str:
        log.append(f"mail {to}")
        return "ok"

    with undo.run() as run:
        assert isinstance(email("a"), Deferred)
        log.append("work")
    assert log == ["work", "mail a"]
    assert run.deferred_results == {"email": ["ok"]}
    with pytest.raises(ZeroDivisionError), undo.run("bad"):
        email("b")
        _ = 1 / 0
    assert "mail b" not in log
    assert undo.journal.steps("bad")[0].status is StepStatus.DROPPED


def test_failing_deferred_rolls_back(undo: Takeback, log: list[str]) -> None:
    @undo.tool(compensate=lambda c: log.append("undo"), undo_failed_calls=True)
    def act() -> None: ...

    @undo.tool(defer=True)
    def email() -> None:
        raise OSError("smtp down")

    with pytest.raises(RollbackIncompleteError) as caught, undo.run():
        act()
        email()
    assert log == ["undo"]
    assert caught.value.report.unknown == ["email#2"]  # the mail may have been sent
    assert isinstance(caught.value.__cause__, OSError)


def test_irreversible_is_reported(undo: Takeback) -> None:
    @undo.tool(irreversible=True)
    def pay() -> None: ...

    with pytest.raises(RollbackIncompleteError, match="irreversible: pay#1"), undo.run("r"):
        pay()
        raise ValueError
    assert status(undo, "r") is RunStatus.INCOMPLETE


def test_failed_call_outcome_is_unknown_unless_undoable(undo: Takeback, log: list[str]) -> None:
    def fail() -> None:
        raise TimeoutError

    undo.tool(compensate=lambda c: log.append(f"undo {c.completed}"), name="safe", undo_failed_calls=True)(fail)
    safe = undo._tools["safe"]
    risky = undo.tool(compensate=lambda c: log.append("never"), name="risky")(fail)
    with pytest.raises(TimeoutError), undo.run() as run:
        run._call(safe, (), {})
    assert log == ["undo False"]
    with pytest.raises(RollbackIncompleteError, match="outcome unknown: risky"), undo.run():
        risky()
    assert log == ["undo False"]


def test_failed_step_that_agent_handled_does_not_block_commit(undo: Takeback) -> None:
    @undo.tool(irreversible=True)
    def flaky() -> None:
        raise OSError

    with undo.run("r"):
        with pytest.raises(OSError):
            flaky()
    assert status(undo, "r") is RunStatus.COMMITTED


def test_compensation_retries_then_continues(undo: Takeback, log: list[str]) -> None:
    attempts = {"flaky": 0, "broken": 0}

    def flaky(call: Call) -> None:
        attempts["flaky"] += 1
        if attempts["flaky"] < 3:
            raise OSError

    def broken(call: Call) -> None:
        attempts["broken"] += 1
        raise OSError("nope")

    first = undo.tool(compensate=flaky, name="first")(lambda: None)
    second = undo.tool(compensate=broken, name="second")(lambda: None)
    with pytest.raises(RollbackIncompleteError) as caught, undo.run("r"):
        first()
        second()
        raise ValueError
    assert attempts == {"flaky": 3, "broken": 3}
    assert caught.value.report.undone == ["first#1"]
    assert caught.value.report.failed == ["second#2"]
    # An incomplete rollback can be retried and does not repeat finished work.
    broken_fixed = undo._tools["second"]
    object.__setattr__(broken_fixed, "compensate", lambda c: log.append("fixed"))
    assert undo.recover("r").complete
    assert log == ["fixed"]
    assert attempts["flaky"] == 3
    with pytest.raises(ValueError, match="already rolled_back"):
        undo.recover("r")


def test_misuse_is_rejected_before_side_effects(undo: Takeback, log: list[str]) -> None:
    @undo.tool(irreversible=True)
    def act(x: Any = None) -> None:
        log.append("acted")

    with pytest.raises(NotInRunError):
        act()
    with pytest.raises(TypeError, match="JSON"), undo.run():
        act(object())
    with pytest.raises(TakebackError, match="nested"), undo.run(), undo.run():
        pass
    run = undo.run("same")
    with run:
        pass
    with pytest.raises(TakebackError, match="once"), run:
        pass
    with pytest.raises(ValueError, match="already exists"), undo.run("same"):
        pass
    assert log == []
    for kwargs in ({}, {"irreversible": True, "defer": True}, {"irreversible": True, "undo_failed_calls": True}):
        with pytest.raises(ValueError):
            undo.tool(**kwargs)
    with pytest.raises(ValueError, match="already registered"):
        undo.tool(defer=True, name="act")(lambda: None)

    async def later(call: Call) -> None: ...

    with pytest.raises(TypeError, match="synchronous"):
        undo.tool(compensate=later, name="z")(lambda: None)
    with pytest.raises(ValueError):
        Takeback(":memory:", attempts=0)


def test_unserialisable_result_still_undone_in_process(undo: Takeback) -> None:
    seen = []

    @undo.tool(compensate=lambda c: seen.append(c.result))
    def make() -> object:
        return marker

    marker = object()
    with pytest.raises(ValueError), undo.run():
        make()
        raise ValueError
    assert seen == [marker]


def test_threads_drain_before_rollback(undo: Takeback, log: list[str]) -> None:
    started = threading.Event()

    @undo.tool(compensate=lambda c: log.append("undo slow"))
    def slow() -> None:
        started.set()
        time.sleep(0.15)
        log.append("slow done")

    with ThreadPoolExecutor() as pool:
        with pytest.raises(ValueError), undo.run():
            context = contextvars.copy_context()
            pool.submit(context.run, slow)
            started.wait()
            raise ValueError
        assert log == ["slow done", "undo slow"]
        with pytest.raises(RunClosedError):
            context.run(slow)


def test_async_run_and_sibling_tasks(undo: Takeback, log: list[str]) -> None:
    async def release(call: Call) -> None:
        await asyncio.sleep(0)
        log.append(f"undo {call.result}")

    @undo.tool(compensate=release)
    async def take(n: int) -> int:
        await asyncio.sleep(0.02 * n)
        if n == 1:
            raise_after.set()
        return n

    raise_after = asyncio.Event()

    async def go() -> None:
        async def fail() -> None:
            await raise_after.wait()
            raise ValueError("sibling")

        async with undo.run("r"):
            await asyncio.gather(take(1), take(5), fail())

    with pytest.raises(ValueError, match="sibling"):
        asyncio.run(go())
    assert log == ["undo 5", "undo 1"]
    assert status(undo, "r") is RunStatus.ROLLED_BACK


def test_repeated_cancellation_cannot_interrupt_rollback(undo: Takeback, log: list[str]) -> None:
    async def slow_undo(call: Call) -> None:
        await asyncio.sleep(0.1)
        log.append("undone")

    @undo.tool(compensate=slow_undo)
    async def act() -> None: ...

    async def go() -> None:
        async def body() -> None:
            async with undo.run():
                await act()
                await asyncio.sleep(10)

        task = asyncio.create_task(body())
        for _ in range(3):
            await asyncio.sleep(0.02)
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert log == ["undone"]


def test_async_deferred_and_mode_checks(undo: Takeback, log: list[str]) -> None:
    @undo.tool(defer=True)
    async def later() -> str:
        log.append("sent")
        return "x"

    @undo.tool(compensate=lambda c: None)
    async def act() -> None: ...

    async def go() -> None:
        async with undo.run() as run:
            await later()
            assert log == []
        assert run.deferred_results == {"later": ["x"]}
        with pytest.raises(TakebackError, match="async with"):
            with undo.run():
                await act()

    asyncio.run(go())


def test_async_failures_mirror_sync_ones(undo: Takeback, log: list[str]) -> None:
    tries = 0

    async def flaky(call: Call) -> None:
        nonlocal tries
        tries += 1
        if tries == 1:
            raise OSError
        log.append("undone")

    async def broken(call: Call) -> None:
        raise OSError("nope")

    async def noop() -> None: ...

    async def boom() -> None:
        raise OSError("smtp")

    first = undo.tool(compensate=flaky, name="first")(noop)
    second = undo.tool(compensate=broken, name="second")(noop)
    third = undo.tool(irreversible=True, name="third")(noop)
    fails = undo.tool(compensate=flaky, name="fails")(boom)
    mail = undo.tool(defer=True, name="mail")(boom)

    async def go() -> None:
        async with undo.run("r"):
            await first()
            await second()
            await third()
            with pytest.raises(OSError, match="smtp"):
                await fails()
            await mail()

    with pytest.raises(RollbackIncompleteError) as caught:
        asyncio.run(go())
    report = caught.value.report
    assert (report.undone, report.failed) == (["first#1"], ["second#2"])
    assert (report.irreversible, report.unknown) == (["third#3"], ["mail#5", "fails#4"])
    assert log == ["undone"]
    # Undoing async tools needs the async recovery method, and says so.
    assert undo.recover("r").failed == ["second#2"]
    error = undo.journal.steps("r")[1].error
    assert error
    assert "arecover" in error


def test_stuck_tool_blocks_commit(tmp_path: Path) -> None:
    undo = Takeback(tmp_path / "j.db", drain_timeout=0.05)
    release, started = threading.Event(), threading.Event()

    @undo.tool(irreversible=True)
    def stuck() -> None:
        started.set()
        release.wait(5)

    with ThreadPoolExecutor() as pool:
        with pytest.raises(RollbackIncompleteError, match="unknown: stuck"), undo.run():
            future = pool.submit(contextvars.copy_context().run, stuck)
            started.wait()
        release.set()
        future.result()
    undo.close()


# Windows has no SIGKILL; there os.kill with SIGTERM ends the process just as abruptly.
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def test_recovery_after_kill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    (tmp_path / "app.py").write_text(
        textwrap.dedent("""
        import os, signal, pathlib
        from takeback import Takeback
        undo = Takeback("j.db", backoff=0.001)
        @undo.tool(compensate=lambda c: pathlib.Path(c.result["file"]).unlink(missing_ok=True))
        def create(name):
            pathlib.Path(name).write_text("x")
            return {"file": name}
        @undo.tool(compensate=lambda c: pathlib.Path(c.args[0]).unlink(missing_ok=True), undo_failed_calls=True)
        def die(name):
            pathlib.Path(name).write_text("half")
            os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
        if __name__ == "__main__":
            with undo.run("crash"):
                create("one"); die("two")
        """)
    )
    monkeypatch.chdir(tmp_path)
    done = subprocess.run([sys.executable, "app.py"], timeout=30)
    assert done.returncode == (KILL if os.name == "nt" else -KILL)
    assert Path("one").exists()
    assert Path("two").exists()
    assert main(["runs", "j.db"]) == 0
    assert "crash  running" in capsys.readouterr().out
    # Windows offers no safe way to ask whether a process is alive, so recovery there needs --force.
    force = ["--force"] if os.name == "nt" else []
    if force:
        assert main(["recover", "crash", "--app", "app:undo"]) == 2
    assert main(["recover", "crash", "--app", "app:undo", *force]) == 0
    assert not Path("one").exists()
    assert not Path("two").exists()
    assert main(["show", "j.db", "crash"]) == 0
    assert capsys.readouterr().out.count("undone") >= 2
    assert main(["recover", "crash", "--app", "app:undo"]) == 2
    assert main(["runs", "missing.db"]) == 2
    if os.name != "nt":
        assert stat.S_IMODE(Path("j.db").stat().st_mode) == 0o600


def test_live_run_is_not_stolen(undo: Takeback) -> None:
    with undo.run("r"):
        assert [r.id for r in undo.unfinished()] == ["r"]
        with pytest.raises(TakebackError, match="may still be working"):
            undo.recover("r")
        info = undo.journal.get_run("r")
        assert info
        assert undo.journal.claim(info)
        assert not undo.journal.claim(info)  # second claimant loses
    with pytest.raises(ValueError, match="no run"):
        undo.recover("zzz")


def test_recover_without_the_tool_loaded(undo: Takeback, tmp_path: Path) -> None:
    @undo.tool(irreversible=True)
    def act() -> None: ...

    with pytest.raises(RollbackIncompleteError), undo.run("r"):
        act()
        raise ValueError
    other = Takeback(tmp_path / "j.db")
    assert other.recover("r").failed == ["act#1"]
    other.close()
