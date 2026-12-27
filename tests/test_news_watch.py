"""تجربة news_watch من غير نت: Google News و TradingView و Yahoo متزيّفين."""
import json
import os
import sys
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backtest"))
os.environ["NEWS_DRY_RUN"] = "false"
os.environ.pop("GEMINI_API_KEY", None)

import egxdata  # noqa: E402
import leadlag as lm  # noqa: E402
import news as nw  # noqa: E402
import news_watch as w  # noqa: E402

TZ = ZoneInfo("Africa/Cairo")
SENT = []
FEED = {}
LL = {"pairs": [{"leader": "COMI", "follower": "CIEB", "lag": 1, "dir": "same", "thr": 3.0,
                 "n_test": 20, "hit_test": 65.0, "avg_test": 0.9}],
      "macro": [{"leader": "@usd", "follower": "ABUK", "lag": 1, "dir": "same", "thr": 1.0,
                 "n_test": 12, "hit_test": 66.7, "avg_test": 1.1}]}
SNAP = {"COMI": {"close": 130, "chg": 4.2, "date": "2026-12-10"},
        "SWDY": {"close": 80, "chg": 0.5, "date": "2026-12-10"},
        "CIEB": {"close": 20, "chg": 0.1, "date": "2026-12-10"}}


def setup(tmp, clock):
    for name in ("STATE", "LOG", "SENT_LL", "ACCOUNT", "PREDS"):
        setattr(w, name, os.path.join(tmp, name + ".json"))
    w.send = lambda text: SENT.append(text)
    w.tickers_all = lambda: ["SWDY", "COMI", "CIEB", "ABUK"]
    w.now = lambda: clock
    w.time.sleep = lambda s: None
    w.macro_moves = lambda: {"@usd": (1.4, "2026-12-11")}
    lm.load = lambda path=None: LL
    egxdata.tv_snapshot = lambda *a, **k: SNAP
    egxdata.load_bars = lambda: {"2026-12-13": {"SWDY": [80, 85, 79, 84, 1, 80], "COMI": [1, 1, 1, 130, 1, 130],
                                                "CIEB": [1, 1, 1, 20, 1, 20]}}
    nw._load_names = lambda: {"SWDY": {"ar": "السويدي إليكتريك", "en": "Elsewedy Electric"},
                              "COMI": {"ar": "التجاري الدولي", "en": "Commercial International Bank"}}
    nw._rss = lambda q, lang, now: FEED.get(q.replace(" when:1d", ""), [])


def test_flow():
    tmp = tempfile.mkdtemp()
    sat = datetime(2026, 12, 12, 18, 0, tzinfo=TZ)
    setup(tmp, sat)
    FEED["\"السويدي إليكتريك\""] = [("السويدي إليكتريك ترتفع 2% في ختام التعاملات", "مصراوي", 0.1)]
    w.main()                                  # أول تشغيلة: بتسجّل وبس (غير الأسهم المرتبطة لآخر جلسة)
    assert len(SENT) == 1 and "CIEB" in SENT[0] and "السويدي" not in SENT[0], SENT
    assert "الدولار" in SENT[0] and "ABUK" in SENT[0], SENT[0]
    SENT.clear()
    FEED["\"السويدي إليكتريك\""] += [
        ("السويدي إليكتريك تفوز بعقد جديد بقيمة 200 مليون دولار في السعودية", "المال", 0.05),
        ("أسهم السويدي ترتفع مع صعود السوق", "مصراوي", 0.04)]          # حركة سعر بس: متتبعتش
    FEED["البنك المركزي المصري أسعار الفائدة"] = [("البنك المركزي المصري يقرر خفض أسعار الفائدة 1%", "الأهرام", 0.02)]
    w.main()
    assert len(SENT) == 1, SENT
    msg = SENT[0]
    assert "🟢 SWDY" in msg and "عقد جديد" in msg, msg
    assert "مع صعود السوق" not in msg, msg
    assert "خفض أسعار الفائدة" in msg and "إيجابي" in msg, msg
    assert "CIEB" not in msg, "الأسهم المرتبطة اتبعتت مرتين"
    assert "مش ضمان" in msg
    SENT.clear()
    w.main()                                  # نفس الأخبار: مفيش حاجة جديدة
    assert SENT == [], SENT
    log = json.load(open(w.LOG, encoding="utf-8"))
    sw = [a for a in log if a["kind"] == "news" and a["t"] == "SWDY"]
    assert sw and sw[0]["res"] == "ok" and sw[0]["excess"] > 0, sw   # السويدي طلع 5% يوم 13/12
    print(msg)


def test_session_hours_no_leadlag():
    SENT.clear()
    tmp = tempfile.mkdtemp()
    thu = datetime(2026, 12, 10, 12, 0, tzinfo=TZ)
    setup(tmp, thu)
    FEED.clear()
    w.macro_moves = lambda: {}
    w.main()
    assert SENT == [], "أثناء الجلسة الأسهم المرتبطة بتتبعت من movers_live مش من هنا"
    sent, log = {}, []
    lines = w.leadlag_lines(LL, SNAP, thu, sent, log, "2026-12-10", live=True)
    assert lines and "الجلسة لسه شغالة" in lines[0] and "CIEB" in lines[1], lines
    assert w.leadlag_lines(LL, SNAP, thu, sent, log, "2026-12-10", live=True) == []   # مرة واحدة في اليوم


def test_rate_limit():
    import requests

    class R:
        status_code = 429

    def boom(q, lang, now):
        raise requests.HTTPError(response=R())
    nw._rss = boom

    def bing_boom(q, lang, now):
        raise w.RateLimited()
    w._bing = bing_boom
    w.PROVIDER["name"] = "google"
    m, per, notes = w.fetch(["SWDY"], {"SWDY": {"ar": "السويدي"}}, datetime.now(TZ))
    assert m == [] and per == {} and notes


def test_daily_results():
    SENT.clear()
    FEED.clear()
    tmp = tempfile.mkdtemp()
    sun = lambda h, m: datetime(2026, 12, 13, h, m, tzinfo=TZ)  # noqa: E731  الأحد: يوم تداول
    setup(tmp, sun(10, 0))
    w.PROVIDER["name"] = "google"
    w._bing = lambda q, lang, now: []
    w.macro_moves = lambda: {}
    egxdata.load_bars = lambda: {"2026-12-10": {"SWDY": [80, 80, 80, 80, 1, 80]}}
    news = lambda t, d, at: {"kind": "news", "at": at, "t": t, "dir": d, "title": "x", "res": None}  # noqa: E731
    json.dump([news("SWDY", 1, "2026-12-10T12:00:00+02:00"), news("SWDY", 1, "2026-12-11T09:00:00+02:00"),   # نفس الخبر مرتين
               news("COMI", 1, "2026-12-12T20:00:00+02:00"), news("CIEB", -1, "2026-12-13T05:00:00+02:00"),
               news("ABUK", 1, "2026-12-13T06:00:00+02:00"),                                                # ماتداولش
               news("CIEB", 1, "2026-12-13T12:00:00+02:00")], open(w.LOG, "w"))                             # نتيجته بكرة
    json.dump({"seen": {}}, open(w.STATE, "w"))
    day = "2026-12-13"
    snap = {"SWDY": {"close": 82, "prev": 80, "date": day}, "COMI": {"close": 126, "prev": 130, "date": day},
            "CIEB": {"close": 20.05, "prev": 20, "date": day}}
    egxdata.tv_snapshot = lambda *a, **k: snap
    hb = lambda: [m for m in SENT if m.startswith("📋")]  # noqa: E731
    w.now = lambda: sun(14, 20)
    w.main()
    assert not hb(), "قبل القفل مفيش رسالة"
    w.now = lambda: sun(15, 10)
    w.main()
    assert len(hb()) == 1, SENT
    msg = hb()[0]
    lines = msg.split("\n")
    assert sum("قلنا" in x for x in lines) == 4, msg
    assert any(x.startswith("✅") and "قلنا هيطلع، وطلع 2.5%" in x for x in lines), msg
    assert any(x.startswith("❌") and "قلنا هيطلع، ونزل 3.1%" in x for x in lines), msg
    assert any(x.startswith("➖") and "قلنا هينزل، وفضل مكانه" in x for x in lines), msg
    assert "ماتداولش" in msg and "النهارده: 1 صح، 1 غلط، 1 ماتحركش" in msg and "3 خبر" in msg and "من 10-12" in msg, msg
    w.now = lambda: sun(15, 40)
    w.main()
    assert len(hb()) == 1, "مرة واحدة في اليوم"
    print(msg)
    # يوم إجازة (الأسعار بتاعة الأحد): مفيش رسالة، والخبر المعلّق بيستنى أول جلسة فعلية
    SENT.clear()
    egxdata.load_bars = lambda: {day: {t: [1, 1, 1, v["close"], 1, v["prev"]] for t, v in snap.items()}}
    w.now = lambda: datetime(2026, 12, 14, 15, 10, tzinfo=TZ)
    w.main()
    assert not hb(), SENT
    egxdata.tv_snapshot = lambda *a, **k: {"CIEB": {"close": 21, "prev": 20.05, "date": "2026-12-15"}}
    w.now = lambda: datetime(2026, 12, 15, 15, 10, tzinfo=TZ)
    w.main()
    assert len(hb()) == 1 and "وطلع 4.7%" in hb()[0], SENT
    egxdata.tv_snapshot = lambda *a, **k: {"CIEB": {"close": 21, "prev": 21, "date": "2026-12-16"}}
    w.now = lambda: datetime(2026, 12, 16, 15, 10, tzinfo=TZ)
    w.main()
    assert hb()[-1].count("\n") == 0 and "مفيش أخبار" in hb()[-1], SENT
    w.now = lambda: datetime(2026, 12, 18, 15, 10, tzinfo=TZ)   # الجمعة
    n = len(hb())
    w.main()
    assert len(hb()) == n


if __name__ == "__main__":
    test_flow()
    test_session_hours_no_leadlag()
    test_rate_limit()
    test_daily_results()
    print("news_watch tests OK")


def test_leadlag_up_only_and_mute():
    thu = datetime(2026, 12, 10, 15, 0, tzinfo=TZ)
    down = {"COMI": {"close": 120, "chg": -5.0, "date": "2026-12-10"}}
    assert w.leadlag_lines(LL, down, thu, {}, [], "2026-12-10"), "الافتراضي: الاتجاهين"
    w.LL_DIRS = "up"
    assert w.leadlag_lines(LL, down, thu, {}, [], "2026-12-10") == [], "up: القايد نازل منبعتش"
    w.LL_DIRS = "both"
    weak = {"COMI": {"close": 130, "chg": 3.5, "date": "2026-12-10"}}
    assert w.leadlag_lines(LL, weak, thu, {}, [], "2026-12-10", live=True) == [], "أثناء الجلسة محتاج هامش"
    assert w.leadlag_lines(LL, weak, thu, {}, [], "2026-12-10")            # بعد القفل يكفي الحد
    bad = [{"kind": "leadlag", "t": "CIEB", "why": "COMI +5.0%", "res": "no"} for _ in range(3)]
    assert w.leadlag_lines(LL, SNAP, thu, {}, bad, "2026-12-10") == [], "زوج فشل 3 مرات في الحقيقي يتسكت"
    log = []
    w.leadlag_lines(LL, SNAP, thu, {}, log, "2026-12-10")
    assert log[0]["pair"] == "COMI>CIEB" and log[0]["lag"] == 1


def test_score_lag2_waits_and_sums():
    flat = {"B": [1, 1, 1, 100, 1, 100], "C": [1, 1, 1, 100, 1, 100]}
    d1 = {"2026-12-13": {"A": [1, 1, 1, 102, 1, 100], **flat}}
    egxdata.load_bars = lambda: d1
    log = [{"kind": "leadlag", "at": "2026-12-10T15:00:00+02:00", "t": "A", "dir": 1, "lag": 2, "res": None}]
    w.score_log(log)
    assert log[0]["res"] is None, "lag 2 لازم يستنى الجلسة التانية"
    egxdata.load_bars = lambda: {**d1, "2026-12-14": {"A": [1, 1, 1, 98.94, 1, 102], **flat}}
    w.score_log(log)
    assert log[0]["res"] == "no" and abs(log[0]["ret"] + 1.06) < 0.02, log   # +2% وبعدين -3% = خسران
