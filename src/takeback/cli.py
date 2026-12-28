"""Command line: inspect a journal and recover crashed runs."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .core import Takeback, TakebackError
from .journal import Journal


def _load(target: str) -> Takeback:
    module, _, name = target.partition(":")
    if not module or not name:
        raise ValueError("--app must look like package.module:name")
    sys.path.insert(0, os.getcwd())
    found = getattr(importlib.import_module(module), name)
    if not isinstance(found, Takeback):
        raise ValueError(f"{target} is not a Takeback instance")
    return found


@contextmanager
def _open(path: Path) -> Iterator[Journal]:
    if not path.exists():
        raise ValueError(f"{path} does not exist")
    journal = Journal(path)
    try:
        yield journal
    finally:
        journal.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="takeback", description="Inspect and recover agent runs.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    runs = sub.add_parser("runs", help="list runs in a journal")
    runs.add_argument("journal", type=Path)
    show = sub.add_parser("show", help="show the steps of one run")
    show.add_argument("journal", type=Path)
    show.add_argument("run")
    recover = sub.add_parser("recover", help="roll back an unfinished run")
    recover.add_argument("run")
    recover.add_argument("--app", required=True, help="package.module:name of your Takeback instance")
    recover.add_argument("--force", action="store_true", help="even if its process may be alive")
    args = parser.parse_args(argv)
    try:
        if args.command == "runs":
            with _open(args.journal) as journal:
                runs_found = journal.runs()
            for info in runs_found:
                started = datetime.fromtimestamp(info.created, timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
                print(f"{info.id}  {info.status.value:<12}  {started}")
        elif args.command == "show":
            with _open(args.journal) as journal:
                steps = journal.steps(args.run)
            for step in steps:
                print(f"{step.seq:>5}  {step.status.value:<11}  {step.tool}  {step.error or ''}".rstrip())
        else:
            report = asyncio.run(_load(args.app).arecover(args.run, force=args.force))
            print(report)
            return 0 if report.complete else 1
    except (TakebackError, ValueError, ImportError, AttributeError) as error:
        print(f"takeback: {error}", file=sys.stderr)
        return 2
    return 0
