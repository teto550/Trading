"""EGX30: الحفظ بعد القفل بس، والمقارنة على نفس التواريخ بالظبط."""
import json
import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import egxdata as eg  # noqa: E402


@pytest.fixture
def index_file(tmp_path, monkeypatch):
    f = tmp_path / "egx30.json"
    f.write_text(json.dumps({"2026-11-23": 50000.0}), encoding="utf-8")
    monkeypatch.setattr(eg, "INDEX_FILE", str(f))
    return f


def test_record_only_after_close(index_file, monkeypatch):
    monkeypatch.setattr(eg, "index_snapshot", lambda: ("2026-12-27", 51000.0))
    assert eg.record_index(datetime(2026, 12, 27, 12, 0, tzinfo=eg.TZ)) is None
    assert "2026-12-27" not in json.loads(index_file.read_text(encoding="utf-8"))
    assert eg.record_index(datetime(2026, 12, 27, 18, 0, tzinfo=eg.TZ)) == "2026-12-27"
    assert eg.index_return("2026-11-23", "2026-12-27") == pytest.approx(2.0)


def test_missing_day_gives_none(index_file):
    assert eg.index_return("2026-11-23", "2026-12-28") is None
    assert eg.index_return("2026-11-22", "2026-11-23") is None
    assert eg.index_return("2026-11-23", "2026-12-28", live=49000.0) == pytest.approx(-2.0)


def test_snapshot_parses_and_rejects_empty(monkeypatch):
    class R:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": self.data}
    ts = datetime(2026, 12, 27, 10, 0, tzinfo=eg.TZ).timestamp()
    monkeypatch.setattr(eg.requests, "post", lambda *a, **k: R([{"s": "EGX:EGX30", "d": [50716.57, ts]}]))
    assert eg.index_snapshot() == ("2026-12-27", 50716.57)
    monkeypatch.setattr(eg.requests, "post", lambda *a, **k: R([]))
    with pytest.raises(ValueError):
        eg.index_snapshot()
