"""
ردود البوت على تليجرام (Telegram Commands): اكتب كود سهم أو اسمه، أو "محفظتي".
وفيه كمان الدوال المشتركة اللي movers_live.py و news_watch.py بيستخدموها: قايمة الأسهم، السعر اللحظي، وإرسال تليجرام.

تنبيهات المتوسطات (20 و50 يوم) اللي كانت هنا اتشالت في ديسمبر 2026: ماكسبتش السوق.

  python monitor_once.py --commands --poll 20000
"""

import os
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

# مكونات EGX 30 (31 خط تداول - فالمور ليها خطين VLMR و VLMRA). القايمة بتتغير
# مع إعادة تشكيل المؤشر، فالمصدر الأساسي هو tickers.txt
EGX30_DEFAULT = ("ABUK.CA,ADIB.CA,ALCN.CA,AMOC.CA,BTFH.CA,CCAP.CA,CLHO.CA,COMI.CA,"
                 "EAST.CA,EFID.CA,EFIH.CA,EGAL.CA,EMFD.CA,ETEL.CA,FWRY.CA,GBCO.CA,"
                 "HELI.CA,HRHO.CA,ISPH.CA,JUFO.CA,MCQE.CA,MFPC.CA,ORAS.CA,ORHD.CA,"
                 "PHDC.CA,RAYA.CA,RMDA.CA,SKPC.CA,TMGH.CA,VLMR.CA,VLMRA.CA")

TICKERS_FILE = "tickers.txt"


def load_tickers():
    """
    الأولوية: متغير TICKERS (لو متحدد) ثم ملف tickers.txt ثم قايمة EGX 30.
    ملف tickers.txt بيتقري بـ regex: أي كود بالشكل XXXX.CA بيتاخد، فتقدر
    تلزق فيه الجدول كله زي ما هو من موقع EGX (ISIN وأسماء وأوزان) والتكرار
    بيتشال لوحده. أي سطر بيبدأ بـ # بيتتجاهل.
    """
    import re
    raw = os.environ.get("TICKERS", "").strip()
    if not raw and os.path.exists(TICKERS_FILE):
        with open(TICKERS_FILE, "r", encoding="utf-8") as f:
            raw = "\n".join(l for l in f if not l.lstrip().startswith("#"))
    if not raw:
        raw = EGX30_DEFAULT
    seen, out = set(), []
    for t in re.findall(r"[A-Za-z0-9]{2,8}\.CA", raw):
        t = t.upper()
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# GGRN اتشال: مش مغطى في yfinance/Yahoo Finance خالص
TICKERS = load_tickers()

TG_OFFSET_FILE = "tg_offset.txt"  # آخر رسالة تليجرام اتردّ عليها (بيحدّثها commands.yml)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")


# ============================================================
# السعر اللحظي
# ============================================================
def fetch_price_mubasher(ticker):
    """الاسم القديم متساب عشان movers_live بيناديه. Mubasher بقى تطبيق Angular (من ~12/11/2026) ومبقاش
    فيه سعر في الصفحة، فالسعر دلوقتي من TradingView scanner (طلب واحد لكل الأسهم، كاش دقيقة)."""
    import egxdata
    price, rec = egxdata.price(ticker)
    today = datetime.now(ZoneInfo("Africa/Cairo")).strftime("%Y-%m-%d")
    if rec.get("date") and rec["date"] != today:
        raise ValueError(f"آخر شمعة عند TradingView بتاريخ {rec['date']} مش النهاردة (إجازة أو السهم موقوف)")
    return float(price)


# ============================================================
# إرسال تليجرام
# ============================================================
def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[تليجرام] التوكن أو chat_id فاضيين")
        return
    import notify
    if not notify.allowed():
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=15)
        if resp.status_code != 200:
            print("[تليجرام] فشل الإرسال:", resp.text)
    except Exception as e:
        print("[تليجرام] خطأ:", e)


# ============================================================
# أوامر تليجرام: اكتب اسم سهم (مثلاً ABUK) والبوت يرد بتحليله.
# من chat_id بتاعك بس.
# ============================================================
def refresh_forecast_files():
    """الـjob بيفضل شغال ساعات، والتقارير اليومية بتحدّث forecast/ و news/ في الـrepo: بنسحبهم قبل كل رد
    (من غير ما نلمس باقي الملفات). لو مش في GitHub Actions أو فشل، بنكمّل بالنسخة اللي عندنا."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    import subprocess
    try:
        subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", os.environ.get("GITHUB_REF_NAME", "main")],
                       check=True, timeout=60)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "forecast", "news", "signals", "data/sectors.json"],
                       check=True, timeout=60)
    except Exception as e:
        print("[توقعات] مقدرتش أحدّث ملفات التوقعات:", e)


def paper_portfolio_text():
    """رد "محفظتي": الحساب التجريبي بأسعار لحظية من TradingView + أوامر الافتتاح الجاية + آخر العمليات."""
    import subprocess
    if os.environ.get("GITHUB_ACTIONS"):
        try:
            subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", os.environ.get("GITHUB_REF_NAME", "main")],
                           check=True, timeout=60)
            subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "signals"], check=True, timeout=60)
        except Exception as e:
            print("[محفظة] مقدرتش أحدّث الملف:", e)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest"))
    import paper_account as pa
    try:
        acc = pa.load()
    except pa.AccountCorrupt as e:
        return f"⚠️ ملف الحساب التجريبي فيه مشكلة ومقدرتش أقراه ({e}). التقرير الجاي هيحاول يصلحه."
    if not acc:
        return "💼 الحساب التجريبي لسه ماتفتحش (بيتفتح بـ100,000 جنيه أول ما تقرير المسا يشتغل)."
    prices = {}
    try:
        import egxdata
        prices = {n: r["close"] for n, r in egxdata.tv_snapshot().items()}
    except Exception as e:
        print("[محفظة] أسعار لحظية فشلت:", e)
    k = pa.live_params()[0]
    eqh = acc.get("equity") or []
    mret = (eqh[-1][2] / eqh[0][2] - 1) * 100 if len(eqh) >= 2 else None
    iret = None
    try:
        import egxdata
        live = None
        try:
            live = egxdata.index_snapshot()[1] if prices else None      # أسعار الأسهم لحظية → المؤشر لحظي زيها
        except Exception as e:
            print("[محفظة] EGX30 فشل:", e)
        if eqh and (live or not prices):
            iret = egxdata.index_return(eqh[0][0], acc.get("last_date"), live)
    except Exception as e:
        print("[محفظة] مقارنة EGX30 فشلت:", e)
    summ = pa.summary_lines(acc, prices, mret)
    if acc["pos"]:
        L = pa.holding_lines(acc, prices, k, mret, idx_ret=iret) + summ[2:]      # الإجمالي جوه المحفظة، وبعده الصفقات المقفولة
    else:
        L = summ + [pa.market_line("مؤشر EGX30", iret, (pa.equity(acc, prices) / acc["capital"] - 1) * 100), ""]
        L.append("📂 مفيش أسهم دلوقتي، الحساب كاش.")
    if acc["orders"]:
        L += ["", "⏳ أوامر مستنية الافتتاح:"]
        for o in acc["orders"]:
            L.append(f"- {'شراء' if o['side'] == 'buy' else 'بيع'} {o['name']}"
                     + (f" بحوالي {pa.money(o['budget'])} جنيه" if o["side"] == "buy" else ""))
    last = acc["history"][-6:]
    if last:
        L += ["", "🧾 آخر العمليات:"] + [pa.trade_line(r) for r in reversed(last)]
    return "\n".join(L)


def handle_telegram_commands():
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    import re
    offset = 0
    if os.path.exists(TG_OFFSET_FILE):
        try:
            offset = int(open(TG_OFFSET_FILE).read().strip() or 0)
        except ValueError:
            pass
    start_offset = offset
    try:
        resp = requests.get(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates",
            params={"offset": offset, "timeout": 0}, timeout=15)
        updates = resp.json().get("result", []) if resp.status_code == 200 else []
    except Exception as e:
        print("[تليجرام] فشل قراءة الرسايل:", e)
        return

    bases = {t.replace(".CA", ""): t for t in TICKERS}
    for u in updates:
        offset = u["update_id"] + 1
        msg = u.get("message") or {}
        # بنرد على صاحب البوت بس
        if str(msg.get("chat", {}).get("id", "")) != str(TELEGRAM_CHAT_ID):
            continue
        text = (msg.get("text") or "").strip()
        if not text:
            continue
        words = [w.upper() for w in re.findall(r"[A-Za-z0-9]{2,8}", text)]
        if any(w in ("ALL", "LIST") for w in words) or text in ("/all", "/list", "الكل"):
            send_telegram("قايمة حالة كل الأسهم (بالمتوسطات) اتشالت، لأنها ماكسبتش السوق.\n"
                          "اكتب كود سهم زي COMI عشان تشوف قرار البوت فيه، أو \"محفظتي\" عشان تشوف الحساب التجريبي.")
            continue
        if any(k in text for k in ("محفظ", "الحساب", "حسابي")) or text.lower() in ("/portfolio", "portfolio"):
            send_long(paper_portfolio_text())
            continue
        ticker = next((bases[w] for w in words if w in bases), None)
        suggestions = None
        fl = None
        try:                                    # قرار البوت في السهم (backtest/forecast_lookup.py)
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest"))
            import forecast_lookup as fl
        except Exception as e:
            print("[توقعات] مش قادر أحمّل forecast_lookup:", e)
        if not ticker and fl:
            try:
                base, suggestions = fl.find_ticker(text, list(bases))
                ticker = bases.get(base) if base else None
            except Exception as e:
                print("[توقعات] فشل البحث بالاسم:", e)
        if ticker:
            base = ticker.replace(".CA", "")
            try:
                refresh_forecast_files()
                live = None
                try:
                    import egxdata
                    live = egxdata.tv_snapshot().get(base)
                except Exception as e:
                    print("[سعر لحظي] فشل:", e)
                news_info = None
                try:
                    import news as nw
                    news_info = nw.news_for([base]).get(base)
                except Exception as e:
                    print("[أخبار] فشل:", e)
                send_long(fl.stock_view(base, live, news_info))
            except Exception as e:
                print("[سهم] فشل:", e)
                send_telegram(f"⚠️ حصلت مشكلة وأنا بجيب بيانات {base}. جرّب تاني بعد شوية.")
        elif suggestions:
            send_telegram("تقصد أنهي سهم؟ " + "، ".join(suggestions) + "\nاكتب الكود بالظبط (زي ABUK).")
        else:
            send_telegram("مش لاقي السهم ده في القايمة. اكتب كود السهم زي ABUK أو COMI، أو اسمه "
                          "(زي \"التجاري الدولي\" أو \"Eastern\")، أو \"محفظتي\".\n\n"
                          "الأكواد: " + ", ".join(bases))

    if offset != start_offset:
        with open(TG_OFFSET_FILE, "w") as f:
            f.write(str(offset))


def send_long(text, limit=3800):
    chunk = ""
    for line in text.split("\n"):
        if len(chunk) + len(line) + 1 > limit and chunk:
            send_telegram(chunk)
            chunk = ""
        chunk += line + "\n"
    if chunk.strip():
        send_telegram(chunk)


def main():
    # --poll N: يفضل شغال N ثانية ويسأل تليجرام كل ~15 ثانية، فالرد بيجي في ثواني بدل ما يستنى cron بتاع
    # GitHub (اللي بيتأخر ساعات). من غير --poll: مرة واحدة.
    poll = 0
    if "--poll" in sys.argv:
        try:
            poll = int(sys.argv[sys.argv.index("--poll") + 1])
        except (ValueError, IndexError):
            poll = 0
    end = time.time() + poll
    handle_telegram_commands()
    while time.time() < end:
        time.sleep(15)
        try:
            handle_telegram_commands()
        except Exception as e:
            print("[تليجرام] خطأ في الدورة:", e)


if __name__ == "__main__":
    if "--commands" not in sys.argv:
        sys.exit("استخدم --commands (تنبيهات المتوسطات اتشالت)")
    main()
