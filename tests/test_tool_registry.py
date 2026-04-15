import json

import pytest

from auton.llm.tool_registry import ToolRegistry


def test_tool_registry_register_and_call():
    registry = ToolRegistry()

    def add(a: int, b: int) -> int:
        return a + b

    registry.register(
        name="add",
        description="Add two numbers",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        },
        func=add,
    )

    assert "add" in registry
    result = registry.call("add", json.dumps({"a": 2, "b": 3}))
    assert result == 5

    schemas = registry.list_schemas()
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "add"


@pytest.mark.asyncio
async def test_tool_registry_call_async():
    registry = ToolRegistry()

    async def async_multiply(a: int, b: int) -> int:
        return a * b

    registry.register(
        name="multiply",
        description="Multiply two numbers",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        },
        func=async_multiply,
    )

    result = await registry.call_async("multiply", json.dumps({"a": 4, "b": 5}))
    assert result == 20

    # call_async should also work with sync functions
    registry.register(
        name="subtract",
        description="Subtract",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        },
        func=lambda a, b: a - b,
    )
    result = await registry.call_async("subtract", json.dumps({"a": 10, "b": 3}))
    assert result == 7
