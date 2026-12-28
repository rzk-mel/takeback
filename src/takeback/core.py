"""Undoable tools: run agent actions as a group that either completes or is rolled back."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import threading
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, ParamSpec, TypeVar, cast

from .journal import Journal, RunInfo, RunStatus, Step, StepStatus

P = ParamSpec("P")
R = TypeVar("R")


class TakebackError(RuntimeError):
    """Base class for errors raised by this package."""


class NotInRunError(TakebackError):
    """An undoable tool was called outside a run."""


class RunClosedError(TakebackError):
    """A tool was called after its run had started to finish."""


class RollbackIncompleteError(TakebackError):
    """Some actions could not be undone. ``report`` says which."""

    def __init__(self, report: RollbackReport) -> None:
        super().__init__(str(report))
        self.report = report


@dataclass(frozen=True)
class Call:
    """What a compensation gets to work with.

    ``result`` is None and ``completed`` is False when the tool raised, or when
    the process died during the call. After a crash, ``result`` is the JSON
    form of the original, so tuples arrive as lists.
    """

    run_id: str
    tool: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    result: Any
    completed: bool


@dataclass
class RollbackReport:
    run_id: str
    undone: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)  # the compensation itself failed
    irreversible: list[str] = field(default_factory=list)  # took effect, cannot be undone
    unknown: list[str] = field(default_factory=list)  # nobody knows whether it took effect

    @property
    def complete(self) -> bool:
        return not (self.failed or self.irreversible or self.unknown)

    def __str__(self) -> str:
        parts = [f"run {self.run_id}: undone {len(self.undone)}"]
        parts += [
            f"{name}: {', '.join(items)}"
            for name, items in (
                ("undo failed", self.failed),
                ("irreversible", self.irreversible),
                ("outcome unknown", self.unknown),
            )
            if items
        ]
        return "; ".join(parts)


@dataclass(frozen=True)
class _Tool:
    name: str
    fn: Callable[..., Any]
    compensate: Callable[[Call], Any] | None
    defer: bool
    undo_failed_calls: bool
    is_async: bool


@dataclass(frozen=True)
class Deferred:
    """Returned by a deferred tool. Real results end up in ``Run.deferred_results``."""

    tool: str
    message: str = "queued; it will run when the whole task succeeds"


_current: ContextVar[Run | None] = ContextVar("takeback_run", default=None)


def _encode(value: Any, what: str) -> str:
    try:
        return json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{what} must be JSON-serialisable so it can be undone after a crash: {error}") from error


class Takeback:
    """Registry of undoable tools plus the journal that records their calls."""

    def __init__(
        self,
        journal: str | Path = "takeback.db",
        *,
        attempts: int = 3,
        backoff: float = 0.5,
        drain_timeout: float = 30.0,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self.journal = Journal(journal)
        self._tools: dict[str, _Tool] = {}
        self._attempts = attempts
        self._backoff = backoff
        self._drain_timeout = drain_timeout

    def close(self) -> None:
        self.journal.close()

    def tool(
        self,
        *,
        compensate: Callable[[Call], Any] | None = None,
        irreversible: bool = False,
        defer: bool = False,
        undo_failed_calls: bool = False,
        name: str | None = None,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """Register a tool with side effects.

        Give exactly one of ``compensate`` (a function that undoes a call),
        ``irreversible=True`` (reported when a rollback happens after it) or
        ``defer=True`` (held back until everything else has succeeded).

        ``undo_failed_calls`` also runs the compensation for calls that raised
        or were cut off. Use it when the compensation is safe to run even if
        the action never happened, for example "delete if exists".
        """
        if sum((compensate is not None, irreversible, defer)) != 1:
            raise ValueError("choose exactly one of compensate, irreversible or defer")
        if undo_failed_calls and compensate is None:
            raise ValueError("undo_failed_calls needs a compensation")
        return self._register(compensate, defer, undo_failed_calls, name)

    def _register(
        self,
        compensate: Callable[[Call], Any] | None,
        defer: bool,
        undo_failed_calls: bool,
        name: str | None,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        def decorate(fn: Callable[P, R]) -> Callable[P, R]:
            key = name or fn.__name__
            if key in self._tools:
                raise ValueError(f"a tool named {key!r} is already registered")
            is_async = inspect.iscoroutinefunction(fn)
            if not is_async and inspect.iscoroutinefunction(compensate):
                raise TypeError(f"{key}: a synchronous tool needs a synchronous compensation")
            spec = _Tool(key, fn, compensate, defer, undo_failed_calls, is_async)
            self._tools[key] = spec

            if is_async:

                @functools.wraps(fn)
                async def awrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                    return await _active(spec)._acall(spec, args, dict(kwargs))

                return cast("Callable[P, R]", awrapper)

            @functools.wraps(fn)
            def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                return cast("R", _active(spec)._call(spec, args, dict(kwargs)))

            return wrapper

        return decorate

    def run(self, run_id: str | None = None) -> Run:
        """Context manager for one task. Use ``with`` or ``async with``."""
        return Run(self, run_id or uuid.uuid4().hex)

    # -- recovery --------------------------------------------------------

    def unfinished(self) -> list[RunInfo]:
        """Runs that neither committed nor finished rolling back."""
        return self.journal.runs(RunStatus.RUNNING, RunStatus.ROLLING_BACK)

    def _claim(self, run_id: str, force: bool) -> None:
        info = self.journal.get_run(run_id)
        if info is None:
            raise ValueError(f"no run {run_id!r}")
        if info.status is RunStatus.COMMITTED or info.status is RunStatus.ROLLED_BACK:
            raise ValueError(f"run {run_id!r} is already {info.status.value}")
        if info.status is not RunStatus.INCOMPLETE and info.maybe_alive and not force:
            raise TakebackError(
                f"run {run_id!r} belongs to process {info.pid} on {info.host}, which may still be working; "
                "pass force=True once you are sure it is not"
            )
        if not self.journal.claim(info):
            raise TakebackError(f"run {run_id!r} was picked up by another process")

    def recover(self, run_id: str, *, force: bool = False) -> RollbackReport:
        """Roll back a run left behind by a crashed process, or retry an incomplete one."""
        self._claim(run_id, force)
        return self._finish(run_id, [self._undo(s) for s in self._plan(run_id)])

    async def arecover(self, run_id: str, *, force: bool = False) -> RollbackReport:
        """Like :meth:`recover`, for runs that used async tools."""
        self._claim(run_id, force)
        return self._finish(run_id, [await self._aundo(s) for s in self._plan(run_id)])

    # -- rollback --------------------------------------------------------

    def _plan(self, run_id: str, live: dict[int, Any] | None = None) -> list[tuple[Step, Call]]:
        """Steps to deal with, newest first."""
        plan = []
        for step in reversed(self.journal.steps(run_id)):
            if step.status in (StepStatus.UNDONE, StepStatus.DROPPED):
                continue
            if step.status is StepStatus.QUEUED:
                self.journal.set_step(step.seq, StepStatus.DROPPED)
                continue
            has_live = live is not None and step.seq in live
            result = live[step.seq] if live is not None and has_live else step.result
            completed = has_live or step.has_result
            plan.append((step, Call(run_id, step.tool, step.args, step.kwargs, result, completed)))
        return plan

    def _decide(self, step: Step, call: Call) -> str | None:
        """Category for a step that needs no compensation, or None to compensate."""
        tool = self._tools.get(step.tool)
        if tool is None:
            return "failed"  # the code that knew how to undo this is not loaded
        if not call.completed and not tool.undo_failed_calls:
            # A tool that raised may still have taken effect, e.g. on a timeout.
            return "unknown"
        return None if tool.compensate else "irreversible"

    def _undo(self, item: tuple[Step, Call]) -> tuple[str, str]:
        step, call = item
        label = f"{step.tool}#{step.seq}"
        category = self._decide(step, call)
        if category:
            return category, label
        compensate = self._tools[step.tool].compensate
        for attempt in range(self._attempts):
            try:
                if inspect.iscoroutinefunction(compensate):
                    raise TakebackError("this compensation is async; use arecover()")
                cast("Callable[[Call], Any]", compensate)(call)
            except Exception as error:
                if self._gave_up(step, attempt, error):
                    return "failed", label
                time.sleep(self._backoff * 2**attempt)
            else:
                break
        self.journal.set_step(step.seq, StepStatus.UNDONE)
        return "undone", label

    async def _aundo(self, item: tuple[Step, Call]) -> tuple[str, str]:
        step, call = item
        label = f"{step.tool}#{step.seq}"
        category = self._decide(step, call)
        if category:
            return category, label
        compensate = cast("Callable[[Call], Any]", self._tools[step.tool].compensate)
        for attempt in range(self._attempts):
            try:
                outcome = compensate(call)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception as error:
                if self._gave_up(step, attempt, error):
                    return "failed", label
                await asyncio.sleep(self._backoff * 2**attempt)
            else:
                break
        self.journal.set_step(step.seq, StepStatus.UNDONE)
        return "undone", label

    def _gave_up(self, step: Step, attempt: int, error: Exception) -> bool:
        if attempt + 1 < self._attempts:
            return False
        self.journal.set_step(step.seq, StepStatus.UNDO_FAILED, error=f"{type(error).__name__}: {error}")
        return True

    def _finish(self, run_id: str, outcomes: list[tuple[str, str]]) -> RollbackReport:
        report = RollbackReport(run_id)
        for category, label in outcomes:
            getattr(report, category).append(label)
        self.journal.set_run(run_id, RunStatus.ROLLED_BACK if report.complete else RunStatus.INCOMPLETE)
        return report


def _active(spec: _Tool) -> Run:
    run = _current.get()
    if run is None:
        raise NotInRunError(
            f"{spec.name} must be called inside `with undo.run():`. If you are inside one, the call was "
            "made on a thread that did not inherit the context; use contextvars.copy_context().run"
        )
    return run


class Run:
    """One task. All registered tools called inside it succeed or are undone together."""

    def __init__(self, owner: Takeback, run_id: str) -> None:
        self.id = run_id
        self.report: RollbackReport | None = None
        self.deferred_results: dict[str, list[Any]] = {}
        self._owner = owner
        self._live: dict[int, Any] = {}
        self._queue: list[tuple[int, _Tool, tuple[Any, ...], dict[str, Any]]] = []
        self._state = threading.Condition()
        self._open = False
        self._is_async = False
        self._inflight = 0
        self._token: Token[Run | None] | None = None

    # -- calls -----------------------------------------------------------

    def _begin(self, tool: _Tool, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int | None:
        if tool.name not in self._owner._tools or self._owner._tools[tool.name] is not tool:
            raise TakebackError(f"{tool.name} belongs to a different Takeback instance")
        if tool.is_async and not self._is_async:
            raise TakebackError(f"{tool.name} is async; open the run with `async with`")
        encoded = _encode([list(args), kwargs], f"arguments of {tool.name}")
        with self._state:
            if not self._open:
                raise RunClosedError(f"run {self.id} is finishing; {tool.name} was not executed")
            if tool.defer:
                seq = self._owner.journal.add_step(self.id, tool.name, encoded, StepStatus.QUEUED)
                self._queue.append((seq, tool, args, kwargs))
                return None
            seq = self._owner.journal.add_step(self.id, tool.name, encoded, StepStatus.STARTED)
            self._inflight += 1
            return seq

    def _succeeded(self, seq: int, result: Any) -> None:
        self._live[seq] = result
        try:
            encoded = json.dumps(result, allow_nan=False)
        except (TypeError, ValueError):
            # The live value is still used by this process; only crash recovery loses it.
            encoded = "null"
        self._owner.journal.set_step(seq, StepStatus.DONE, result=encoded)

    def _failed(self, seq: int, error: BaseException) -> None:
        self._owner.journal.set_step(seq, StepStatus.FAILED, error=f"{type(error).__name__}: {error}")

    def _end(self) -> None:
        with self._state:
            self._inflight -= 1
            self._state.notify_all()

    def _call(self, tool: _Tool, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        seq = self._begin(tool, args, kwargs)
        if seq is None:
            return Deferred(tool.name)
        try:
            result = tool.fn(*args, **kwargs)
            self._succeeded(seq, result)
            return result
        except BaseException as error:
            if seq not in self._live:
                self._failed(seq, error)
            raise
        finally:
            self._end()

    async def _acall(self, tool: _Tool, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        seq = self._begin(tool, args, kwargs)
        if seq is None:
            return Deferred(tool.name)
        try:
            result = await tool.fn(*args, **kwargs)
            self._succeeded(seq, result)
            return result
        except BaseException as error:
            if seq not in self._live:
                self._failed(seq, error)
            raise
        finally:
            self._end()

    # -- lifecycle -------------------------------------------------------

    def _enter(self, is_async: bool) -> None:
        if self._token is not None:
            raise TakebackError("a run can only be entered once")
        if _current.get() is not None:
            raise TakebackError("runs cannot be nested")
        self._owner.journal.create_run(self.id)
        self._is_async = is_async
        self._open = True
        self._token = _current.set(self)

    def _stop_accepting(self) -> None:
        with self._state:
            self._open = False

    def _leave(self) -> None:
        if self._token is not None:
            _current.reset(self._token)

    def _next_deferred(self) -> tuple[int, _Tool, tuple[Any, ...], dict[str, Any]] | None:
        if not self._queue:
            return None
        item = self._queue.pop(0)
        self._owner.journal.set_step(item[0], StepStatus.STARTED)
        return item

    def _deferred_done(self, seq: int, tool: _Tool, result: Any) -> None:
        self._succeeded(seq, result)
        self.deferred_results.setdefault(tool.name, []).append(result)

    def _conclude(self, outcomes: list[tuple[str, str]], cause: BaseException) -> None:
        self.report = self._owner._finish(self.id, outcomes)
        if not self.report.complete:
            raise RollbackIncompleteError(self.report) from cause

    def __enter__(self) -> Run:
        self._enter(is_async=False)
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._stop_accepting()
        self._leave()
        with self._state:  # tools on other threads may still be working
            self._state.wait_for(lambda: self._inflight == 0, self._owner._drain_timeout)
        if error is None:
            try:
                self._commit()
                return
            except BaseException as failure:
                self._rollback(failure)
                raise
        self._rollback(error)

    def _commit(self) -> None:
        if self._inflight:
            raise TakebackError(f"{self._inflight} tool calls did not finish in time")
        while item := self._next_deferred():
            seq, tool, args, kwargs = item
            try:
                result = tool.fn(*args, **kwargs)
            except BaseException as error:
                self._failed(seq, error)
                raise
            self._deferred_done(seq, tool, result)
        self._owner.journal.set_run(self.id, RunStatus.COMMITTED)

    def _rollback(self, cause: BaseException) -> None:
        self._owner.journal.set_run(self.id, RunStatus.ROLLING_BACK)
        plan = self._owner._plan(self.id, self._live)
        self._conclude([self._owner._undo(item) for item in plan], cause)

    async def __aenter__(self) -> Run:
        self._enter(is_async=True)
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._stop_accepting()
        self._leave()
        # Run to completion in a separate task, so cancelling the caller a second
        # time cannot abandon a rollback half-way.
        task = asyncio.ensure_future(self._aclose(error))
        cancelled: asyncio.CancelledError | None = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as again:
                if task.cancelled():
                    raise
                cancelled = again
            except BaseException:  # noqa: S110  # nosec B110 - re-raised by task.result() below
                pass
        task.result()
        if cancelled is not None and error is None:
            raise cancelled

    async def _aclose(self, error: BaseException | None) -> None:
        deadline = time.monotonic() + self._owner._drain_timeout
        # Tools may finish on worker threads, so poll instead of using an asyncio primitive.
        while self._inflight and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        if error is None:
            try:
                await self._acommit()
                return
            except BaseException as failure:
                await self._arollback(failure)
                raise
        await self._arollback(error)

    async def _acommit(self) -> None:
        if self._inflight:
            raise TakebackError(f"{self._inflight} tool calls did not finish in time")
        while item := self._next_deferred():
            seq, tool, args, kwargs = item
            try:
                result = tool.fn(*args, **kwargs)
                if tool.is_async:
                    result = await result
            except BaseException as error:
                self._failed(seq, error)
                raise
            self._deferred_done(seq, tool, result)
        self._owner.journal.set_run(self.id, RunStatus.COMMITTED)

    async def _arollback(self, cause: BaseException) -> None:
        self._owner.journal.set_run(self.id, RunStatus.ROLLING_BACK)
        plan = self._owner._plan(self.id, self._live)
        self._conclude([await self._owner._aundo(item) for item in plan], cause)
