from unittest.mock import MagicMock

from auton.memory.store import MemoryStore


def test_memory_store_adds_and_searches():
    client = MagicMock()
    client.search.return_value = {
        "results": [{"memory": "sales data is daily frequency"}]
    }
    store = MemoryStore(client=client)
    store.add("sales data is daily frequency", agent_id="experimenter")
    results = store.search("frequency", agent_id="experimenter")
    client.add.assert_called_once_with(
        "sales data is daily frequency", user_id="experimenter"
    )
    client.search.assert_called_once_with("frequency", user_id="experimenter")
    assert len(results) >= 1


def test_memory_isolation():
    client = MagicMock()

    def search_side_effect(query, user_id):
        stores = {
            "experimenter": [{"memory": "experimenter secret"}],
            "researcher": [{"memory": "researcher secret"}],
        }
        return {"results": stores.get(user_id, [])}

    client.search.side_effect = search_side_effect
    store = MemoryStore(client=client)
    store.add("experimenter secret", agent_id="experimenter")
    store.add("researcher secret", agent_id="researcher")
    exp_results = store.search("secret", agent_id="experimenter")
    res_results = store.search("secret", agent_id="researcher")
    exp_texts = [r["memory"] for r in exp_results]
    res_texts = [r["memory"] for r in res_results]
    assert "experimenter secret" in exp_texts
    assert "experimenter secret" not in res_texts
    assert "researcher secret" in res_texts
    assert "researcher secret" not in exp_texts


def test_shared_memory_readable_by_all():
    client = MagicMock()
    client.search.return_value = {
        "results": [{"memory": "dataset path is /data/sales.csv"}]
    }
    store = MemoryStore(client=client)
    store.add_shared("dataset path is /data/sales.csv")
    client.add.assert_called_with(
        "dataset path is /data/sales.csv",
        user_id="shared",
        metadata={"scope": "global"},
    )
    exp_results = store.search("dataset path", agent_id="experimenter")
    res_results = store.search("dataset path", agent_id="researcher")
    assert len(exp_results) >= 1
    assert len(res_results) >= 1
