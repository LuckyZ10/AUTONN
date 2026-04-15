import json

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
