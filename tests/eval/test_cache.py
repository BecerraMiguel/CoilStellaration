import numpy as np

from coilgen.eval.cache import MetricsCache, coilset_key, read_jsonl, repair_jsonl


def test_round_trip_is_exact(tmp_path):
    value = {"metrics": [0.1 + 0.2, np.pi * 1e-9, float("nan"), float("inf")], "a": 1.0}
    MetricsCache("physics", "v1", tmp_path).add({"k1": value})
    again = MetricsCache("physics", "v1", tmp_path)
    np.testing.assert_array_equal(again.get("k1")["metrics"], value["metrics"])
    assert "k1" in again and "k2" not in again and len(again) == 1
    assert len(MetricsCache("physics", "v2", tmp_path)) == 0


def test_interrupted_write(tmp_path):
    cache = MetricsCache("desc", "v1", tmp_path)
    cache.add({"a": {"x": 1}, "b": {"x": 2}})
    text = cache.path.read_text()
    cache.path.write_text(text[:-4])  # the last record was cut
    again = MetricsCache("desc", "v1", tmp_path)
    assert "a" in again and "b" not in again
    again.add({"a": {"x": 99}, "b": {"x": 2}, "c": {"x": 3}})
    final = MetricsCache("desc", "v1", tmp_path)
    assert [final.get(k)["x"] for k in "abc"] == [1, 2, 3]
    repair_jsonl(cache.path)
    assert len(cache.path.read_text().splitlines()) == len(read_jsonl(cache.path)) == 3


def test_key_depends_on_everything():
    c, i = np.ones((5, 3, 15)), np.ones(5)
    args = ("physics", "v1", "b", 3, c, i)
    base = coilset_key(*args)
    assert base == coilset_key(*args[:4], c.astype(np.float32), i)
    changed = [("desc", 0), ("v2", 1), ("b2", 2), (2, 3), (c + 1e-15, 4), (i * 2, 5)]
    keys = {coilset_key(*args[:j], x, *args[j + 1 :]) for x, j in changed}
    assert len(keys | {base}) == 7
