from auton.memory.store import MemoryStore


def test_memory_store_adds_and_searches():
    store = MemoryStore()
    store.add("sales data is daily frequency", agent_id="experimenter")
    results = store.search("frequency", agent_id="experimenter")
    assert len(results) == 1
    assert "sales data is daily frequency" in results[0]["message"]


def test_memory_isolation():
    store = MemoryStore()
    store.add("experimenter secret", agent_id="experimenter")
    store.add("researcher secret", agent_id="researcher")
    exp_results = store.search("secret", agent_id="experimenter")
    res_results = store.search("secret", agent_id="researcher")
    exp_texts = [r["message"] for r in exp_results]
    res_texts = [r["message"] for r in res_results]
    assert "experimenter secret" in exp_texts
    assert "experimenter secret" not in res_texts
    assert "researcher secret" in res_texts
    assert "researcher secret" not in exp_texts


def test_shared_memory_readable_by_all():
    store = MemoryStore()
    store.add_shared("dataset path is /data/sales.csv")
    exp_results = store.search("dataset path", agent_id="experimenter")
    assert len(exp_results) == 0  # shared is separate agent_id
    shared_results = store.search_shared("dataset path")
    assert len(shared_results) == 1


def test_memory_persistence(tmp_path):
    store = MemoryStore(store_dir=str(tmp_path))
    store.add("test message", agent_id="test_agent")
    log_file = tmp_path / "test_agent.jsonl"
    assert log_file.exists()
    assert "test message" in log_file.read_text()
