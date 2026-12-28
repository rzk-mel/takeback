"""Decorated tools must work when a framework calls them."""

import asyncio
from pathlib import Path

import pytest

from takeback import Takeback


def test_langchain_tool_sync_and_async(tmp_path: Path) -> None:
    tools = pytest.importorskip("langchain_core.tools")
    undo = Takeback(tmp_path / "j.db")
    undone: list[str] = []

    @tools.tool
    @undo.tool(compensate=lambda c: undone.append(c.result))
    def reserve(room: str) -> str:
        """Reserve a room."""
        return f"res-{room}"

    assert set(reserve.args) == {"room"}
    with pytest.raises(ValueError), undo.run():
        assert reserve.invoke({"room": "a"}) == "res-a"
        raise ValueError

    async def go() -> None:
        async with undo.run():
            await reserve.ainvoke({"room": "b"})  # LangChain runs this on a worker thread
            raise ValueError

    with pytest.raises(ValueError):
        asyncio.run(go())
    assert undone == ["res-a", "res-b"]
    undo.close()


def test_openai_agents_tool(tmp_path: Path) -> None:
    agents = pytest.importorskip("agents")
    undo = Takeback(tmp_path / "j.db")

    @agents.function_tool
    @undo.tool(irreversible=True)
    def pay(amount: int) -> str:
        """Pay an amount."""
        return "ok"

    assert set(pay.params_json_schema["properties"]) == {"amount"}
    undo.close()
