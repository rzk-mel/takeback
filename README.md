# takeback

[![CI](https://github.com/rzk-mel/takeback/actions/workflows/ci.yml/badge.svg)](https://github.com/rzk-mel/takeback/actions/workflows/ci.yml)

**Undo for agents.** Your agent books the flight, books the hotel, then fails on step three. takeback cancels the hotel
and the flight, in that order, even if the process was killed half-way.

No runtime dependencies; the journal is a SQLite file.

```text
  do     book_flight F1
  do     book_hotel H1
  undo   book_hotel H1
  undo   book_flight F1
failed: visa check failed
run trip-42: undone 2
bookings left: {}
```

That is real output from [`examples/trip.py`](examples/trip.py).

## Install

Needs Python 3.10 or newer.

```bash
pip install git+https://github.com/rzk-mel/takeback
```

## Use

Say how each action is undone:

```python
from takeback import Takeback

undo = Takeback("journal.db")


@undo.tool(compensate=lambda call: api.cancel(call.result["ref"]))
def book_flight(to: str) -> dict: ...


@undo.tool(irreversible=True)  # reported if a rollback happens afterwards
def wire_transfer(amount: int) -> str: ...


@undo.tool(defer=True)  # held back until everything else has succeeded
def email_itinerary(to: str) -> None: ...


with undo.run("trip-42"):  # or `async with`, for async tools
    agent.invoke("Plan my trip to Dubai")
```

If the block raises, completed actions are undone newest first and the exception continues. If something could not be
undone you get `RollbackIncompleteError`, whose `report` lists exactly what is left for a person to fix.

A failed tool call that your agent catches and handles does not trigger a rollback. Only leaving the block with an
exception does.

The decorator keeps the signature, so it goes underneath your framework's own, for example `@langchain_core.tools.tool`
or `@agents.function_tool`. Both are covered by [integration tests](tests/test_integrations.py).

## After a crash

```bash
takeback runs journal.db
takeback show journal.db trip-42
takeback recover trip-42 --app my_app.tools:undo
```

or `undo.unfinished()` and `undo.recover(run_id)` at start-up. Recovery refuses to touch a run whose process may still
be alive, and only one of several workers can claim it. On Windows, or for a run
started on another machine, that cannot be checked, so confirm the process is gone and add `--force`.

## Writing a compensation

- **Make it safe to repeat.** It is retried with backoff (3 attempts by default), and a crash between undoing and
  recording it means it runs again.
- **Think about calls that failed.** After a timeout nobody knows whether the action happened, so takeback reports it as
  *outcome unknown* instead of guessing. If your compensation is harmless when there is nothing to undo, add
  `undo_failed_calls=True` and it runs in that case too, with `call.completed` set to False.
- Arguments must be JSON-serialisable; this is checked before the tool runs. Results should be. If one is not, normal
  rollback still gets the real object, but recovery after a crash gets None.

## Limits

- This is a saga, not a database transaction. Other people can see the booking before it is cancelled.
- Put every tool with side effects behind the decorator. takeback cannot undo what it does not see.
- Calling a registered tool outside a run raises `NotInRunError`. Threads you start yourself need
  `contextvars.copy_context().run`; asyncio tasks and LangChain's worker threads inherit the run.
- The journal uses SQLite in WAL mode, so keep it on a local disk, not a network share. It stores arguments and results
  in clear text, readable only by the owner on Linux and macOS.

MIT licensed. See [CONTRIBUTING](CONTRIBUTING.md) and [SECURITY](SECURITY.md).
