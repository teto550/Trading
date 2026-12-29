"""إرسال تليجرام: بيعيد المحاولة، وبيقول الحقيقة لو فشل، ومبيطبعش التوكن."""
import os
import sys

import pytest
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "backtest"), ROOT]
import backtest as bt  # noqa: E402
import notify  # noqa: E402
import tomorrow_report as tr  # noqa: E402


class R:
    def __init__(self, code):
        self.status_code, self.ok, self.text = code, code < 400, "x"


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(notify, "allowed", lambda: True)
    monkeypatch.setattr(bt.time, "sleep", lambda s: None)
    calls, plan = [], []

    def fake(url, **kw):
        calls.append(kw["data"]["text"])
        x = plan.pop(0) if plan else 200
        if x == "reset":
            raise requests.ConnectionError(f"reset {url}")
        return R(x)
    monkeypatch.setattr(requests, "post", fake)
    return calls, plan


def test_retry_after_reset(post, capsys):
    calls, plan = post
    plan += ["reset", 502]
    assert tr.send_long("hi") is True and len(calls) == 3
    assert "SECRET" not in capsys.readouterr().out


def test_failure_is_reported(post):
    calls, plan = post
    plan += ["reset"] * 4
    assert tr.send_long("hi") is False and len(calls) == 4


def test_rejection_not_retried(post):
    calls, plan = post
    plan += [400]
    assert tr.send_long("hi") is False and len(calls) == 1


def test_one_failed_part_fails_all(post):
    _calls, plan = post
    plan += [400, 200]
    assert tr.send_long("a" * 30 + "\n" + "b" * 30, limit=40) is False
