"""الحساب التجريبي: ملف بايظ ميتحولش لحساب جديد، وgit_sync ميسيبش علامات conflict."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backtest"))
import paper_account as pa  # noqa: E402

ACC = {"capital": 100000.0, "cash": 60000.0, "fee": 0.002, "start": "2026-11-23", "last_date": "2026-12-15",
       "pos": {"SNFC": {"shares": 1100}}, "orders": [], "history": [{"date": "2026-11-29"}],
       "equity": [["2026-12-15", 97055.99, 0.958887]], "alerts": {}}


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True)


@pytest.fixture
def acct(tmp_path, monkeypatch):
    f = tmp_path / "signals" / "account.json"
    f.parent.mkdir()
    monkeypatch.setattr(pa, "FILE", str(f))
    monkeypatch.setattr(pa, "ROOT", str(tmp_path))
    return f


def test_conflict_markers_take_latest_side(acct):
    good = json.dumps(ACC, indent=1).splitlines()
    i = next(k for k, ln in enumerate(good) if '"orders"' in ln)
    broken = good[:i] + ["<<<<<<< Updated upstream", ' "orders": [{"side": "buy", "name": "CIEB"}],', "=======",
                         ' "orders": [],', ">>>>>>> Stashed changes"] + good[i + 1:]
    acct.write_text("\n".join(broken), encoding="utf-8")
    acc = pa.load()
    assert acc["orders"] == [] and acc["start"] == "2026-11-23"
    assert json.loads(acct.read_text(encoding="utf-8"))["cash"] == 60000.0   # اتحفظ مصلّح


def test_broken_without_history_raises_not_reset(acct):
    acct.write_text('{"cash": 1,', encoding="utf-8")
    with pytest.raises(pa.AccountCorrupt):
        pa.load()


def test_missing_file_is_none(acct):
    assert pa.load() is None


def test_recovers_last_good_from_git(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    f = repo / "signals" / "account.json"
    f.parent.mkdir()
    f.write_text(json.dumps(ACC), encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "good")
    f.write_text("<<<<<<< x\n{garbage", encoding="utf-8")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "bad")
    monkeypatch.setattr(pa, "FILE", str(f))
    monkeypatch.setattr(pa, "ROOT", str(repo))
    acc = pa.load()
    assert acc["start"] == "2026-11-23" and acc["pos"] == {"SNFC": {"shares": 1100}}


def test_git_sync_worktree_leaves_job_files_alone(tmp_path, monkeypatch):
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    work = tmp_path / "work"
    git(tmp_path, "clone", "-q", str(origin), str(work))
    (work / "signals").mkdir()
    (work / "signals" / "account.json").write_text(json.dumps(ACC), encoding="utf-8")
    (work / "movers_state.json").write_text("{}", encoding="utf-8")
    git(work, "add", ".")
    git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    git(work, "push", "-q", "origin", "main")
    # حد تاني (news watch) عمل push في نفس الوقت
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(origin), str(other))
    (other / "news.json").write_text('{"a": 1}', encoding="utf-8")
    git(other, "add", ".")
    git(other, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "news")
    git(other, "push", "-q", "origin", "main")
    # الـjob عنده ملفات متعدلة ومش متعملها commit + الحساب اتغير
    (work / "movers_state.json").write_text('{"dirty": true}', encoding="utf-8")
    acc = dict(ACC, cash=1234.0)
    monkeypatch.setattr(pa, "FILE", str(work / "signals" / "account.json"))
    monkeypatch.setattr(pa, "ROOT", str(work))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    pa.save(acc)
    pa.git_sync()
    assert json.loads((work / "movers_state.json").read_text()) == {"dirty": True}
    git(other, "pull", "-q", "origin", "main")
    assert json.loads((other / "signals" / "account.json").read_text())["cash"] == 1234.0
    assert (other / "news.json").exists()
    assert "<<<<<<<" not in (work / "signals" / "account.json").read_text()


def test_guard_restores_broken_json(tmp_path):
    repo = tmp_path / "g"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "a.json").write_text('{"ok": 1}', encoding="utf-8")
    (repo / "b.json").write_text('{"ok": 1}', encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    (repo / "a.json").write_text('<<<<<<< Updated upstream\n{"ok": 2}\n=======\n{}\n>>>>>>> Stashed changes\n')
    (repo / "b.json").write_text('{"ok": 3}', encoding="utf-8")
    subprocess.run([sys.executable, os.path.join(ROOT, "ci_state_guard.py")], cwd=repo, check=True)
    assert json.loads((repo / "a.json").read_text()) == {"ok": 1}
    assert json.loads((repo / "b.json").read_text()) == {"ok": 3}


def test_holding_lines_clear():
    acc = {"fee": 0.0015, "capital": 100000.0, "cash": 75000.0, "pos": {
        "SNFC": {"shares": 1100, "entry_px": 11.3407, "cost": 12499.72, "last_px": 12.36, "peak_px": 12.4, "atr": 0.02},
        "OLFI": {"shares": 604, "entry_px": 20.57, "cost": 12449.31, "last_px": 18.90, "peak_px": 20.57, "atr": 0.027}}}
    txt = "\n".join(pa.holding_lines(acc, mkt_ret=-4.1, idx_ret=3.0))
    assert "الشرقية الوطنية للأمن الغذائي (SNFC)" in txt and "عبور لاند" in txt, txt
    assert "اشترينا بـ 11.34 ← دلوقتي 12.36" in txt
    assert "✅ مكسب +1,096 جنيه | +8.8%" in txt and "🟩" in txt
    assert "🔻 خسارة -1,034 جنيه | -8.3%" in txt and "🟥" in txt
    assert txt.index("SNFC") < txt.index("OLFI")                    # الكسبان الأول
    assert "الفلوس اللي في الأسهم: دفعنا 24,949 ← قيمتها دلوقتي 25,012 جنيه" in txt, txt
    assert "✅ مكسب +63 جنيه | +0.3%" in txt and "كسبانين 1 وخسرانين 1" in txt
    assert "المحفظة كلها (أسهم + كاش 75,000): بدأت بـ 100,000 ← دلوقتي 100,012 جنيه" in txt
    assert "متوسط كل الأسهم في نفس الفترة -4.1% (إحنا أحسن)" in txt
    assert "مؤشر EGX30 في نفس الفترة +3.0% (هو أحسن مننا)" in txt
    assert "مؤشر EGX30: مش متاح دلوقتي" in "\n".join(pa.holding_lines(acc, mkt_ret=-4.1))
    assert pa.company_name("ZZZZ") == "ZZZZ"


def test_bought_date_and_duration():
    import datetime as dt
    D = dt.date
    assert pa.held_text(D(2026, 12, 27), D(2026, 12, 27)) == "النهاردة"
    assert pa.held_text(D(2026, 12, 26), D(2026, 12, 27)) == "يوم واحد"
    assert pa.held_text(D(2026, 12, 21), D(2026, 12, 27)) == "6 أيام"
    assert pa.held_text(D(2026, 11, 29), D(2026, 12, 27)) == "28 يوم"
    assert pa.held_text(D(2026, 11, 29), D(2026, 12, 29)) == "شهر"
    assert pa.held_text(D(2026, 11, 29), D(2027, 1, 3)) == "شهر و5 أيام"
    assert pa.held_text(D(2027, 1, 31), D(2027, 3, 1)) == "شهر ويوم"
    assert pa.held_text(D(2026, 1, 5), D(2027, 3, 9)) == "سنة وشهرين"
    acc = {"fee": 0.002, "capital": 1000.0, "cash": 0.0, "pos": {
        "SNFC": {"shares": 10, "entry_px": 10, "cost": 100, "last_px": 11, "peak_px": 11, "atr": 0.02,
                 "entry_date": "2026-11-29", "days": 20}}}
    txt = "\n".join(pa.holding_lines(acc, today=D(2026, 12, 27)))
    assert "📅 اشتريناه يوم الأحد 29 نوفمبر 2026" in txt, txt
    assert "⏳ عدّى عليه 28 يوم (20 جلسة تداول)" in txt, txt
    acc["pos"]["SNFC"].update(entry_date="2026-12-27", days=0)
    assert "📅 اشتريناه النهاردة (الأحد 27 ديسمبر 2026)" in "\n".join(pa.holding_lines(acc, today=D(2026, 12, 27)))
