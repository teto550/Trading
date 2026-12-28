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
import news as nw  # noqa: E402
import news_watch as w  # noqa: E402

TZ = ZoneInfo("Africa/Cairo")
SENT = []
FEED = {}
SNAP = {"COMI": {"close": 130, "chg": 4.2, "date": "2026-12-10"},
        "SWDY": {"close": 80, "chg": 0.5, "date": "2026-12-10"},
        "CIEB": {"close": 20, "chg": 0.1, "date": "2026-12-10"}}


def setup(tmp, clock):
    for name in ("STATE", "LOG", "ACCOUNT", "PREDS"):
        setattr(w, name, os.path.join(tmp, name + ".json"))
    w.send = lambda text: SENT.append(text)
    w.tickers_all = lambda: ["SWDY", "COMI", "CIEB", "ABUK"]
    w.now = lambda: clock
    w.time.sleep = lambda s: None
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
    w.main()                                  # أول تشغيلة: بتسجّل وبس
    assert SENT == [], SENT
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
    assert "مرتبط" not in msg and "CIEB" not in msg, "الأسهم المرتبطة اتشالت"
    assert "مش ضمان" in msg
    SENT.clear()
    w.main()                                  # نفس الأخبار: مفيش حاجة جديدة
    assert SENT == [], SENT
    log = json.load(open(w.LOG, encoding="utf-8"))
    sw = [a for a in log if a["kind"] == "news" and a["t"] == "SWDY"]
    assert sw and sw[0]["res"] == "ok" and sw[0]["excess"] > 0, sw   # السويدي طلع 5% يوم 13/12
    print(msg)


def test_macro_dir():
    assert w.macro_dir("البنك المركزي المصري يقرر خفض أسعار الفائدة 1%") == 1
    assert w.macro_dir("البنك المركزي المصري يقرر رفع أسعار الفائدة 1%") == -1
    assert w.macro_dir("البنك المركزي المصري يقرر تثبيت أسعار الفائدة") == 0
    assert w.macro_dir("توقعات بخفض أسعار الفائدة في مصر") == 0
    assert w.macro_dir("الفيدرالي يقرر خفض أسعار الفائدة والبورصة المصرية تترقب") == 0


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
    test_macro_dir()
    test_rate_limit()
    test_daily_results()
    print("news_watch tests OK")
