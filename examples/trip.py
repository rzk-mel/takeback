"""A booking agent whose last step fails. Nothing is left half-done."""

import tempfile
from pathlib import Path

from takeback import Call, Takeback

undo = Takeback(Path(tempfile.mkdtemp()) / "journal.db")
bookings: dict[str, str] = {}


def cancel(call: Call) -> None:
    bookings.pop(call.result["ref"], None)  # safe to repeat
    print(f"  undo   {call.tool} {call.result['ref']}")


@undo.tool(compensate=cancel)
def book_flight(to: str) -> dict[str, str]:
    bookings["F1"] = to
    print("  do     book_flight F1")
    return {"ref": "F1"}


@undo.tool(compensate=cancel)
def book_hotel(city: str) -> dict[str, str]:
    bookings["H1"] = city
    print("  do     book_hotel H1")
    return {"ref": "H1"}


@undo.tool(defer=True)
def email_itinerary(to: str) -> None:
    print("  this line is never printed, because the run fails")


try:
    with undo.run("trip-42") as run:
        book_flight("DXB")
        book_hotel("Dubai")
        email_itinerary("traveller@example.com")
        raise RuntimeError("visa check failed")
except RuntimeError as error:
    print(f"failed: {error}\n{run.report}\nbookings left: {bookings}")
