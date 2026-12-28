"""SQLite journal of tool calls. Every state change is durable before it is acted on."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, status TEXT NOT NULL, host TEXT NOT NULL, pid INTEGER NOT NULL,
    created REAL NOT NULL, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(id),
    tool TEXT NOT NULL, args TEXT NOT NULL, status TEXT NOT NULL,
    result TEXT, error TEXT, created REAL NOT NULL, updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS steps_by_run ON steps (run_id, seq);
"""


class RunStatus(str, Enum):
    RUNNING = "running"
    ROLLING_BACK = "rolling_back"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    INCOMPLETE = "incomplete"  # rollback finished, but something could not be undone


class StepStatus(str, Enum):
    STARTED = "started"  # the call may or may not have taken effect
    DONE = "done"
    FAILED = "failed"  # the tool raised
    QUEUED = "queued"  # held back until the run succeeds
    DROPPED = "dropped"  # was queued, never executed
    UNDONE = "undone"
    UNDO_FAILED = "undo_failed"


@dataclass(frozen=True)
class RunInfo:
    id: str
    status: RunStatus
    host: str
    pid: int
    created: float
    updated: float

    @property
    def maybe_alive(self) -> bool:
        """False only when the owning process is known to be gone."""
        if self.host != socket.gethostname():
            return True
        if self.pid == os.getpid():
            return True
        if os.name == "nt":  # pragma: no cover - os.kill would terminate the process
            return True
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True


@dataclass(frozen=True)
class Step:
    seq: int
    run_id: str
    tool: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    status: StepStatus
    result: Any
    has_result: bool
    error: str | None


class Journal:
    """Thread-safe access to one journal file."""

    def __init__(self, path: str | Path) -> None:
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=30)
        if str(path) != ":memory:" and os.name != "nt":
            os.chmod(path, 0o600)  # arguments and results can be sensitive
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def create_run(self, run_id: str) -> None:
        now = time.time()
        with self._lock:
            try:
                self._db.execute(
                    "INSERT INTO runs VALUES (?,?,?,?,?,?)",
                    (run_id, RunStatus.RUNNING.value, socket.gethostname(), os.getpid(), now, now),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError(f"run id {run_id!r} already exists") from error

    def set_run(self, run_id: str, status: RunStatus) -> None:
        with self._lock:
            self._db.execute("UPDATE runs SET status=?, updated=? WHERE id=?", (status.value, time.time(), run_id))

    def claim(self, info: RunInfo) -> bool:
        """Take over an unfinished run. Only one of several claimants succeeds."""
        with self._lock:
            cursor = self._db.execute(
                "UPDATE runs SET status=?, host=?, pid=?, updated=? WHERE id=? AND status=? AND updated=?",
                (
                    RunStatus.ROLLING_BACK.value, socket.gethostname(), os.getpid(), time.time(),
                    info.id, info.status.value, info.updated,
                ),
            )  # fmt: skip
            return cursor.rowcount == 1

    def get_run(self, run_id: str) -> RunInfo | None:
        return next(iter(self._runs("WHERE id=?", (run_id,))), None)

    def runs(self, *statuses: RunStatus) -> list[RunInfo]:
        if not statuses:
            return self._runs("ORDER BY created", ())
        marks = ",".join("?" * len(statuses))
        return self._runs(f"WHERE status IN ({marks}) ORDER BY created", tuple(s.value for s in statuses))

    def _runs(self, where: str, params: tuple[Any, ...]) -> list[RunInfo]:
        # `where` is always one of the literals above.
        query = f"SELECT id, status, host, pid, created, updated FROM runs {where}"  # noqa: S608  # nosec B608
        with self._lock:
            rows = self._db.execute(query, params).fetchall()
        return [RunInfo(r[0], RunStatus(r[1]), *r[2:]) for r in rows]

    def add_step(self, run_id: str, tool: str, args: str, status: StepStatus) -> int:
        now = time.time()
        with self._lock:
            cursor = self._db.execute(
                "INSERT INTO steps (run_id, tool, args, status, created, updated) VALUES (?,?,?,?,?,?)",
                (run_id, tool, args, status.value, now, now),
            )
            return int(cursor.lastrowid or 0)

    def set_step(
        self, seq: int, status: StepStatus, *, result: str | None = None, error: str | None = None
    ) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE steps SET status=?, result=COALESCE(?, result), error=COALESCE(?, error), updated=?"
                " WHERE seq=?",
                (status.value, result, error, time.time(), seq),
            )

    def steps(self, run_id: str) -> list[Step]:
        with self._lock:
            rows = self._db.execute(
                "SELECT seq, run_id, tool, args, status, result, error FROM steps WHERE run_id=? ORDER BY seq",
                (run_id,),
            ).fetchall()
        out = []
        for seq, run, tool, raw, status, result, error in rows:
            args, kwargs = json.loads(raw)
            value = None if result is None else json.loads(result)
            out.append(
                Step(seq, run, tool, tuple(args), kwargs, StepStatus(status), value, result is not None, error)
            )
        return out
