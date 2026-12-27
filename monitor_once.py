"""
================================================================
   EGX Alert Monitor - أداة مراقبة وتنبيه بس (مش تنفيذ)
================================================================
البوت ده **مش بينفذ ولا صفقة**، حقيقية ولا حتى وهمية. دوره الوحيد:
يراقب الأسهم في القايمة، ولما إشارة الترند المُثبتة (نفس منطق
trend_following اللي اتأكدنا منه بالباكتست وخارج العينة) تتغيّر
فعليًا، يبعتلك تنبيه على تليجرام - وانت تقرر تشتري/تبيع بنفسك من
حسابك الحقيقي أو لأ.

منطق الإشارة (زي الباكتست بالظبط):
  - تنبيه شرا: السعر بقى فوق المتوسطين (20 و50 يوم) بعد ما ماكانش
  - تنبيه بيع/تحذير: السعر كسر المتوسط الطويل (50 يوم) بعد ما كان
    البوت بعتلك تنبيه شرا قبل كده على نفس السهم

مفيش كاش، مفيش "درجة ثقة"، مفيش محفظة وهمية - الملف ده أبسط بكتير
من نسخة التداول الوهمي اللي كانت شغالة قبل كده، لأن مفيش داعي لكل
حسابات المحفظة لما مفيش تنفيذ أصلاً.

⚠️ التنبيهات دي مبنية على استراتيجية اتأكدنا إنها بتحقق ميزة صغيرة
بس حقيقية (مش overfitting) - لكنها برضو بتاخد جزء صغير من أي صعود
قوي، ومفيش ضمان ربح. راجع كل تنبيه بنفسك قبل أي قرار حقيقي.
================================================================
"""

import os
import sys
import json
import csv
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import requests

# مكونات EGX 30 (31 خط تداول - فالمور ليها خطين VLMR و VLMRA). القايمة بتتغير
# مع إعادة تشكيل المؤشر، فالمصدر الأساسي هو TICKERS في monitor.yml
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

LOOKBACK_WINDOW = 20
TREND_FILTER_WINDOW = 50
# بنحتفظ بقفلات يومية (مش قراءات كل 15 دقيقة) - 60 يوم كفاية للـ SMA50
HISTORY_WINDOW = 60
STATE_FILE = "state.json"
ALERT_LOG_FILE = "alert_log.csv"
TG_OFFSET_FILE = "tg_offset.txt"  # آخر رسالة تليجرام اتردّ عليها (بيحدّثها commands.yml)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
FORCE_RUN = os.environ.get("FORCE_RUN", "false").lower() == "true"

# لو السعر الجديد مختلف عن آخر سعر معروف بنسبة أكبر من الحد ده،
# هنتأكد منه عن طريق yfinance قبل ما نصدقه
PRICE_SANITY_THRESHOLD = 0.20
JUMP_CONFIRM_RUNS = 2  # عدد الـ runs اللي لازم السعر الجديد يثبت فيها قبل تعديل التاريخ
# لو قفزات كتير حصلت في نفس الـ run (أكتر من 3% من الأسهم) ده غالبًا عطل في مصدر
# الأسعار مش تقسيمات حقيقية، فبنتجاهلها كلها ومبنعدّلش أي تاريخ
JUMP_SYSTEMIC_FRACTION = 0.03
LAST_SOURCE = {}  # آخر مصدر سعر لكل سهم (للتشخيص في اللوج)
JUMP_LOG = []  # قفزات الـ run الحالي (بيتعالجوا مرة واحدة بعد ما كل الأسهم تخلص)

# لو الإشارات في run واحد أكتر من العدد ده، بتتبعت في رسالة واحدة مختصرة
ALERT_DIGEST_THRESHOLD = 5

# التقرير اليومي: بيتبعت لوحده مرة في اليوم بعد الساعة 2 الضهر بتوقيت القاهرة.
# DAILY_FOCUS = أسهم بتاخد تحليل كامل في التقرير (غيرها من env في monitor.yml)
DAILY_FOCUS = [t.strip().upper() for t in os.environ.get(
    "DAILY_FOCUS", "COMI.CA,EFIH.CA,EFID.CA,ABUK.CA").split(",") if t.strip()]
DAILY_REPORT_AFTER = (14, 30)   # تقرير نهاية الجلسة: بعد الساعة دي (القاهرة) في أيام التداول
MORNING_REPORT_FROM_HOUR = 9    # تقرير بداية الجلسة: من الساعة دي...
MORNING_REPORT_TO_HOUR = 13     # ...لحد الساعة دي (القاهرة)، مرة واحدة في اليوم
NEAR_SIGNAL_PCT = 2.0       # "قريب من إشارة" = أقل من 2% بعيد عن المتوسط
TOP_N = int(os.environ.get("TOP_N", "5"))   # عدد الأسهم في كل قسم من التقرير
# أقصى عدد أسهم في جدول التوقع اليومي (0 = كل الأسهم). الباقي بتاخده بكتابة الكود.
FORECAST_TABLE_MAX = int(os.environ.get("FORECAST_TABLE_MAX", "60"))


# ============================================================
# مواعيد تداول EGX
# ============================================================
def is_market_open_now():
    cairo = datetime.now(ZoneInfo("Africa/Cairo"))
    trading_days = {6, 0, 1, 2, 3}
    if cairo.weekday() not in trading_days:
        return False
    market_open = cairo.replace(hour=10, minute=0, second=0, microsecond=0)
    # القفل 2:30، بنكمّل لحد 3:15 عشان run بعد القفل مباشرة يلقط سعر الإقفال النهائي
    market_close = cairo.replace(hour=15, minute=15, second=0, microsecond=0)
    return market_open <= cairo <= market_close


def needs_close_catchup(state):
    """GitHub بيأخّر الـ cron (أحيانًا لبعد القفل بساعات). لو الـ run جه متأخر في يوم
    تداول وبعد القفل ولسه أسعار النهاردة ماتسجلتش، بنعمل تحديث واحد لسعر الإقفال
    عشان التنبيهات والتقرير اليومي ميضيعوش."""
    cairo = datetime.now(ZoneInfo("Africa/Cairo"))
    if cairo.weekday() not in {6, 0, 1, 2, 3}:
        return False
    if (cairo.hour, cairo.minute) < (14, 30):
        return False
    today = cairo.strftime("%Y-%m-%d")
    updated = sum(1 for t in TICKERS
                  if state["stocks"][t]["dates"] and state["stocks"][t]["dates"][-1] == today)
    return updated < max(1, len(TICKERS) // 2)


# ============================================================
# الحالة المحفوظة - بس قفلات الأيام وآخر إشارة اتبعتت، من غير أي
# محفظة أو كاش
# ============================================================
def default_stock_state():
    # daily = قفلة كل يوم تداول، dates = تاريخ كل قفلة (بتوقيت القاهرة)
    # initialized = السهم اتعمله تهيئة صامتة (من غير تنبيه) أول ما التاريخ اكتمل
    return {"dates": [], "daily": [], "last_signal": "NONE",  # NONE / BUY / SELL
            "initialized": False}


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = {}
    stocks = raw.get("stocks", {})
    for ticker in TICKERS:
        if ticker not in stocks:
            stocks[ticker] = default_stock_state()
        else:
            stocks[ticker].setdefault("last_signal", "NONE")
            stocks[ticker].setdefault("dates", [])
            stocks[ticker].setdefault("daily", [])
            stocks[ticker].pop("prices", None)  # تنسيق قديم (قراءات كل 15 دقيقة)
            # الأسهم اللي عندها تاريخ كامل بالفعل متحسبش جديدة
            stocks[ticker].setdefault(
                "initialized", len(stocks[ticker]["daily"]) >= TREND_FILTER_WINDOW)
    return {"stocks": stocks, "meta": raw.get("meta", {})}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def append_alert_log(ticker, signal, price, sma20, sma50):
    file_exists = os.path.exists(ALERT_LOG_FILE)
    with open(ALERT_LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "ticker", "signal", "price", "sma20", "sma50"])
        writer.writerow([
            datetime.now(ZoneInfo("Africa/Cairo")).strftime("%Y-%m-%d %H:%M:%S"),
            ticker, signal, f"{price:.2f}", f"{sma20:.2f}", f"{sma50:.2f}",
        ])


# ============================================================
# جلب السعر (نفس منطق الفحص القديم - Mubasher أول، yfinance احتياطي،
# مع فحص أمان للقفزات الغريبة)
# ============================================================
def fetch_price_mubasher(ticker):
    """الاسم القديم متساب عشان movers_live بيناديه. Mubasher بقى تطبيق Angular (من ~12/11/2026) ومبقاش
    فيه سعر في الصفحة، فالسعر دلوقتي من TradingView scanner (طلب واحد لكل الأسهم، كاش دقيقة)."""
    import egxdata
    price, rec = egxdata.price(ticker)
    today = datetime.now(ZoneInfo("Africa/Cairo")).strftime("%Y-%m-%d")
    if rec.get("date") and rec["date"] != today:
        raise ValueError(f"آخر شمعة عند TradingView بتاريخ {rec['date']} مش النهاردة (إجازة أو السهم موقوف)")
    LAST_SOURCE[ticker] = {"src": "tradingview", "snip": f"close={price} prev={rec.get('prev')} date={rec.get('date')}"}
    return float(price)


def fetch_price_yfinance(ticker):
    import yfinance as yf
    # Yahoo بيتأخر عن السوق المصري جلسة أو أكتر، وfast_info مفيهوش تاريخ، فكان بيرجّع
    # سعر قديم ويتصدق (مثلاً SAIB اتسجّل بسعر 7 أكتوبر بدل سعر النهاردة وطلعت إشارة بيع غلط).
    # دلوقتي بنقبل سعر yfinance بس لو آخر يوم في بياناته هو النهاردة، وإلا السهم بيتخطّى
    # للـ run الجاي بدل ما نسجّل سعر قديم.
    data = yf.Ticker(ticker).history(period="5d", interval="1d")
    if data.empty:
        raise ValueError("مفيش بيانات متاحة")
    last_date = data.index[-1].date()
    today = datetime.now(ZoneInfo("Africa/Cairo")).date()
    if last_date != today:
        raise ValueError(f"بيانات yfinance قديمة (آخر يوم {last_date}) فمش هتتستخدم")
    LAST_SOURCE[ticker] = {"src": "yfinance-history", "snip": ""}
    return float(data.iloc[-1]["Close"])


def fetch_price(ticker, prev_price=None):
    try:
        price = fetch_price_mubasher(ticker)
    except Exception as e:
        print(f"  [TradingView] فشل الجلب ({e})، هجرب yfinance كـ fallback")
        return fetch_price_yfinance(ticker)

    if prev_price and prev_price > 0:
        change = abs(price - prev_price) / prev_price
        if change > PRICE_SANITY_THRESHOLD:
            print(f"  [تنبيه] قفزة سعر غريبة من Mubasher ({change:.1%})، بيتأكد من yfinance...")
            try:
                yf_price = fetch_price_yfinance(ticker)
                yf_change = abs(yf_price - prev_price) / prev_price
                if yf_change < change * 0.5:
                    print(f"  [تنبيه] سعر Mubasher يبدو غير موثوق، هستخدم yfinance بدالاً: {yf_price:.2f}")
                    return yf_price
            except Exception as e2:
                print(f"  [تنبيه] فشل التأكد من yfinance ({e2})، هكمل بسعر Mubasher زي ما هو")

    return price


# ============================================================
# التنبيه والشرح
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


def fallback_explanation(signal, price, sma20, sma50):
    if signal == "BUY":
        return (f"السعر ({price:.2f}) بقى فوق المتوسط القريب ({sma20:.2f}) "
                f"والمتوسط الطويل ({sma50:.2f}) مع بعض - إشارة ترند صاعد جديد.")
    return (f"السعر ({price:.2f}) كسر المتوسط الطويل ({sma50:.2f}) - "
            f"إشارة إن الترند الصاعد ضعف أو انكسر.")


def explain_alert(signal, price, sma20, sma50):
    if not GEMINI_API_KEY:
        return fallback_explanation(signal, price, sma20, sma50)
    try:
        from google import genai
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = f"""اكتب جملتين بس بالعربي البسيط (مصري) تشرح لمستثمر عادي
ليه ظهرت الإشارة دي، من غير مقدمة ولا خاتمة:

الإشارة: {"بداية ترند صاعد" if signal == "BUY" else "انكسار الترند الصاعد"}
السعر الحالي: {price:.2f}
المتوسط القريب (20 يوم): {sma20:.2f}
المتوسط الطويل (50 يوم): {sma50:.2f}
"""
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = (resp.text or "").strip()
        return text if text else fallback_explanation(signal, price, sma20, sma50)
    except Exception as e:
        print("  [Gemini] فشل، هستخدم شرح تلقائي:", e)
        return fallback_explanation(signal, price, sma20, sma50)


# ============================================================
# القفلات اليومية
# ============================================================
def update_daily(stock_state, price):
    today = datetime.now(ZoneInfo("Africa/Cairo")).strftime("%Y-%m-%d")
    dates = stock_state.setdefault("dates", [])
    daily = stock_state.setdefault("daily", [])
    if dates and dates[-1] == today:
        daily[-1] = price  # نفس اليوم: حدّث القفلة
    else:
        dates.append(today)
        daily.append(price)
    stock_state["dates"] = dates[-HISTORY_WINDOW:]
    stock_state["daily"] = daily[-HISTORY_WINDOW:]


def adjust_for_corporate_actions(values):
    """
    EGX عنده حد يومي ±10%، فأي قفزة أكبر من 20% في يوم واحد يبقى غالبًا
    تقسيم أو أسهم مجانية (مش حركة سعر حقيقية). بنعدّل الأسعار اللي قبل
    القفزة بنفس النسبة عشان المتوسطات ما تتبوظش.
    """
    a = [float(x) for x in values]
    for i in range(len(a) - 1, 0, -1):
        ratio = a[i] / a[i - 1]
        if ratio < 0.8 or ratio > 1.25:
            print(f"  [تعديل] قفزة بنسبة {ratio:.3f} عند القفلة رقم {i} - اتعدّلت الأسعار اللي قبلها")
            a[:i] = [x * ratio for x in a[:i]]
    return a


def seed_history(ticker, stock_state):
    import yfinance as yf
    h = yf.Ticker(ticker).history(period="6mo", interval="1d")["Close"].dropna()
    if h.empty:
        raise ValueError("مفيش تاريخ متاح من yfinance")
    h = h.tail(HISTORY_WINDOW)
    stock_state["daily"] = adjust_for_corporate_actions(h)
    stock_state["dates"] = [d.strftime("%Y-%m-%d") for d in h.index]
    print(f"  [seed] اتملّى {len(stock_state['daily'])} يوم تاريخ من yfinance")


# ============================================================
# توقع الجلسة الجاية (تقدير إحصائي من توزيع التغيرات اليومية
# الفعلية للسهم في آخر ~60 يوم - مش نموذج تنبؤ ولا ضمان)
# ============================================================
def compute_outlook(daily, price, trend_up, trend_broken):
    arr = np.array(daily[-HISTORY_WINDOW:], dtype=float)
    rets = np.diff(arr) / arr[:-1]
    n = len(rets)
    if n < 20 or len(daily) < TREND_FILTER_WINDOW:
        return None

    # 1) احتمال صعود/هبوط: نسبة أيام الصعود والهبوط في تاريخ السهم نفسه،
    #    مع تهدئة ناحية 50% (K) عشان العينة صغيرة وماتديش ثقة زيادة.
    #    الأيام الثابتة (إجازات/سهم واقف) بتتشال من الحساب.
    K = 20
    ups = int((rets > 0).sum())
    downs = int((rets < 0).sum())
    p_up = (ups + K / 2) / (ups + downs + K) * 100
    p_down = 100 - p_up

    # 2) تأكيد الصعود فنيًا: كام مؤشر من 5 بيأيد الصعود
    sma20 = float(np.mean(daily[-LOOKBACK_WINDOW:]))
    sma50 = float(np.mean(daily[-TREND_FILTER_WINDOW:]))
    checks = [
        price > sma20,
        price > sma50,
        sma20 > sma50,
        price > daily[-6],
        price > daily[-21],
    ]
    k = sum(checks)
    tech = k / len(checks) * 100
    if tech >= 60:
        label = "صعود 📈"
    elif tech <= 40:
        label = "هبوط 📉"
    else:
        label = "محايد ➖"

    # 3) رينج السعر لو صعد / لو هبط: من توزيع حركات الصعود (أو الهبوط)
    #    الفعلية للسهم - من المئين 10 للمئين 90
    up_r = rets[rets > 0]
    dn_r = rets[rets < 0]
    if len(up_r) < 5:
        up_r = np.array([0.0, abs(rets).max()])
    if len(dn_r) < 5:
        dn_r = np.array([-abs(rets).max(), 0.0])
    up_lo, up_hi = np.percentile(up_r, [10, 90])
    dn_lo, dn_hi = np.percentile(dn_r, [10, 90])  # dn_lo = أكبر هبوط
    return {
        "label": label,
        "p_up": float(p_up),
        "p_down": float(p_down),
        "tech": float(tech),
        "tech_k": k,
        "up_low": price * (1 + up_lo),
        "up_high": price * (1 + up_hi),
        "down_low": price * (1 + dn_lo),
        "down_high": price * (1 + dn_hi),
        "days": n,
        "flat_frac": float((rets == 0).mean()),
    }


# ============================================================
# معالجة سهم واحد - بس بيحسب الإشارة وبيقارنها بآخر إشارة معروفة،
# مفيش تنفيذ ولا محفظة خالص
# ============================================================
def process_stock(ticker, stock_state):
    today_str = datetime.now(ZoneInfo("Africa/Cairo")).strftime("%Y-%m-%d")
    # لو yfinance معندوش تاريخ السهم ده، منعيدش المحاولة غير مرة في اليوم
    if (len(stock_state.get("daily", [])) < TREND_FILTER_WINDOW
            and stock_state.get("seed_failed_on") != today_str):
        try:
            seed_history(ticker, stock_state)
            stock_state.pop("seed_failed_on", None)
        except Exception as e:
            stock_state["seed_failed_on"] = today_str
            print(f"  فشل seed: {e}")

    # تاريخ قديم (مثلاً بعد ما مصدر السعر وقع أيام): نعيد ملاه من yfinance عشان المتوسطات متبقاش فيها فجوة
    dts = stock_state.get("dates", [])
    if dts and stock_state.get("seed_failed_on") != today_str:
        gap = (datetime.strptime(today_str, "%Y-%m-%d") - datetime.strptime(dts[-1], "%Y-%m-%d")).days
        if gap > 6:
            try:
                seed_history(ticker, stock_state)
                print(f"  [seed] التاريخ كان واقف من {gap} يوم، اتعاد ملاه")
            except Exception as e:
                stock_state["seed_failed_on"] = today_str
                print(f"  فشل إعادة الملء: {e}")

    daily = stock_state.get("daily", [])
    prev_price = daily[-1] if daily else None

    try:
        price = fetch_price(ticker, prev_price=prev_price)
    except Exception as e:
        print(f"  خطأ في جلب السعر: {e}")
        return None

    # سعر صفر أو سالب = بيانات غير صالحة (غالبًا سهم موقوف أو الصفحة مفيهاش سعر)
    if price is None or price <= 0:
        print(f"  [تجاهل] سعر غير صالح ({price}) - غالبًا السهم موقوف، هحاول في الـ run الجاي")
        return None

    # قفزة أكبر من 20% في يوم: حد EGX اليومي 10%، فغالبًا تقسيم/أسهم مجانية أو
    # بيانات غلط. هنا بس بنسجلها ونتجاهل السعر، والقرار (تأكيد/تجاهل) بيتاخد
    # بعد ما كل الأسهم تخلص في handle_jumps.
    if prev_price and abs(price - prev_price) / prev_price > PRICE_SANITY_THRESHOLD:
        pend = stock_state.get("pending_jump")
        if pend and abs(price - pend["price"]) / pend["price"] <= 0.05:
            pend["count"] += 1
        else:
            pend = {"price": price, "count": 1}
        stock_state["pending_jump"] = pend
        info = LAST_SOURCE.get(ticker, {})
        JUMP_LOG.append({"ticker": ticker, "prev": prev_price, "price": price,
                         "src": info.get("src", "?"), "snip": info.get("snip", "")})
        print(f"  [قفزة] {prev_price:.2f} -> {price:.2f} (تأكيد {pend['count']}/{JUMP_CONFIRM_RUNS})، اتجاهلت مؤقتًا")
        print(f"    المصدر: {info.get('src', '?')} | الجزء المقروء: {info.get('snip', '')}")
        return None
    stock_state.pop("pending_jump", None)

    update_daily(stock_state, price)
    daily = stock_state["daily"]

    if len(daily) < TREND_FILTER_WINDOW:
        print(f"  بنجمع بيانات: {len(daily)}/{TREND_FILTER_WINDOW}  |  السعر: {price:.2f}")
        return None

    sma20 = float(np.mean(daily[-LOOKBACK_WINDOW:]))
    sma50 = float(np.mean(daily[-TREND_FILTER_WINDOW:]))

    trend_up = price > sma20 and price > sma50
    trend_broken = price < sma50

    status = "ترند صاعد" if trend_up else ("ترند منكسر" if trend_broken else "محايد")

    # أول مرة السهم يتضاف: تهيئة صامتة بدل ما كل سهم صاعد يبعت "بداية ترند"
    if not stock_state.get("initialized"):
        stock_state["last_signal"] = "BUY" if trend_up else "NONE"
        stock_state["initialized"] = True
        print(f"  [تهيئة] السعر: {price:.2f} | SMA20: {sma20:.2f} | SMA50: {sma50:.2f} | "
              f"الحالة: {status} - من غير تنبيه")
        return {"ticker": ticker, "signal": "INIT", "status": status}

    alert_signal = None
    if trend_up and stock_state["last_signal"] != "BUY":
        alert_signal = "BUY"
        stock_state["last_signal"] = "BUY"
    elif trend_broken and stock_state["last_signal"] == "BUY":
        alert_signal = "SELL"
        stock_state["last_signal"] = "SELL"

    print(f"  السعر: {price:.2f} | SMA20: {sma20:.2f} | SMA50: {sma50:.2f} | "
          f"الحالة: {status} | آخر إشارة: {stock_state['last_signal']}")

    if alert_signal:
        explanation = explain_alert(alert_signal, price, sma20, sma50)
        append_alert_log(ticker, alert_signal, price, sma20, sma50)
        outlook = compute_outlook(daily, price, trend_up, trend_broken)
        return {"ticker": ticker, "signal": alert_signal, "price": price,
                "sma20": sma20, "sma50": sma50, "explanation": explanation,
                "outlook": outlook}
    return None


def format_outlook(o):
    if not o:
        return ""
    return (
        f"📊 حالة الترند دلوقتي: {o['label']} ({o['tech_k']} من 5 مؤشرات فنية بتأيد الصعود)\n"
        f"حركة السهم المعتادة في يوم صعود: {o['up_low']:.2f} - {o['up_high']:.2f} جنيه\n"
        f"حركته المعتادة في يوم هبوط: {o['down_low']:.2f} - {o['down_high']:.2f} جنيه\n"
        f"(وصف لحركة آخر {o['days']} يوم، مش توقع للجلسة الجاية)\n\n"
    )


def forecast_table(state):
    rows = []
    for t in TICKERS:
        daily = state["stocks"][t]["daily"]
        if len(daily) < TREND_FILTER_WINDOW:
            continue
        price = daily[-1]
        o = compute_outlook(daily, price, False, False)
        if o:
            rows.append((o["tech"], o["p_up"], t.replace(".CA", ""), o))
    if not rows:
        return ""
    rows.sort(key=lambda r: (-r[0], -r[1]))
    total = len(rows)
    if FORECAST_TABLE_MAX and total > FORECAST_TABLE_MAX:
        rows = rows[:FORECAST_TABLE_MAX]
        title = (f"📊 حالة الترند - أقوى {len(rows)} سهم من {total}\n"
                 f"(اكتب كود أي سهم تاني وهيجيلك تحليله)")
    else:
        title = ("📊 حالة الترند - كل الأسهم\n"
                 "(مرتبة من الأقوى فنيًا)")
    lines = [title,
             "الاسم: مؤشرات | حركة صعود معتادة | حركة هبوط معتادة", ""]
    for tech, p_up, name, o in rows:
        arrow = "📈" if tech >= 60 else ("📉" if tech <= 40 else "➖")
        lines.append(f"{arrow} {name}: {o['tech_k']}/5 | "
                     f"{o['up_low']:.2f}-{o['up_high']:.2f} | "
                     f"{o['down_low']:.2f}-{o['down_high']:.2f}")
    lines += ["", "⚠️ وصف فني للحالة الحالية، مش توقع ولا توصية ولا ضمان."]
    return "\n".join(lines)


# ============================================================
# أوامر تليجرام: اكتب اسم سهم (مثلاً ABUK) والبوت يرد بتحليله.
# بيتعالج مع كل run (مش لحظي) ومن chat_id بتاعك بس.
# ============================================================
def analyze_stock_text(ticker, stock_state):
    name = ticker.replace(".CA", "")
    daily = stock_state.get("daily", [])
    dates = stock_state.get("dates", [])
    if len(daily) < TREND_FILTER_WINDOW:
        return (f"📊 {name}\nلسه بيجمع بيانات ({len(daily)}/{TREND_FILTER_WINDOW} يوم) "
                f"- مفيش تحليل كفاية دلوقتي.")
    price = daily[-1]
    sma20 = float(np.mean(daily[-LOOKBACK_WINDOW:]))
    sma50 = float(np.mean(daily[-TREND_FILTER_WINDOW:]))
    trend_up = price > sma20 and price > sma50
    trend_broken = price < sma50
    status = "ترند صاعد 📈" if trend_up else ("ترند منكسر 📉" if trend_broken else "محايد ➖")

    def pct(a, b):
        return (a / b - 1) * 100

    chg5 = pct(price, daily[-6]) if len(daily) > 5 else 0.0
    chg20 = pct(price, daily[-21]) if len(daily) > 20 else 0.0
    last = {"BUY": "شراء (الترند صاعد من وقتها)", "SELL": "بيع (الترند اتكسر)",
            "NONE": "مفيش إشارة لسه"}.get(stock_state.get("last_signal", "NONE"), "-")
    date = dates[-1] if dates else "-"
    outlook = compute_outlook(daily, price, trend_up, trend_broken)
    return (
        f"📊 {name} - تحليل\n"
        f"آخر سعر محفوظ: {price:.2f} جنيه ({date})\n"
        f"الحالة: {status}\n"
        f"المتوسط 20 يوم: {sma20:.2f} (السعر {pct(price, sma20):+.1f}%)\n"
        f"المتوسط 50 يوم: {sma50:.2f} (السعر {pct(price, sma50):+.1f}%)\n"
        f"التغير: 5 أيام {chg5:+.1f}%  |  20 يوم {chg20:+.1f}%\n"
        f"آخر إشارة: {last}\n\n"
        f"{format_outlook(outlook)}"
        f"⚠️ تحليل فني بسيط مبني على القفلات اليومية، مش توصية."
    )


def overview_text(state):
    groups = {"ترند صاعد": [], "ترند منكسر": [], "محايد": [], "بيجمع بيانات": []}
    for t in TICKERS:
        daily = state["stocks"][t]["daily"]
        name = t.replace(".CA", "")
        if len(daily) < TREND_FILTER_WINDOW:
            groups["بيجمع بيانات"].append(name)
            continue
        price = daily[-1]
        sma20 = float(np.mean(daily[-LOOKBACK_WINDOW:]))
        sma50 = float(np.mean(daily[-TREND_FILTER_WINDOW:]))
        if price > sma20 and price > sma50:
            groups["ترند صاعد"].append(name)
        elif price < sma50:
            groups["ترند منكسر"].append(name)
        else:
            groups["محايد"].append(name)
    icons = {"ترند صاعد": "📈", "ترند منكسر": "📉", "محايد": "➖", "بيجمع بيانات": "⏳"}
    lines = [f"{icons[k]} {k} ({len(v)}): {', '.join(v)}" for k, v in groups.items() if v]
    return "📋 حالة كل الأسهم\n" + "\n".join(lines)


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


def handle_telegram_commands(state):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    import re
    meta = state.setdefault("meta", {})
    offset = meta.get("tg_offset", 0)
    if os.path.exists(TG_OFFSET_FILE):
        try:
            offset = max(offset, int(open(TG_OFFSET_FILE).read().strip() or 0))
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
        meta["tg_offset"] = offset
        msg = u.get("message") or {}
        # بنرد على صاحب البوت بس
        if str(msg.get("chat", {}).get("id", "")) != str(TELEGRAM_CHAT_ID):
            continue
        text = (msg.get("text") or "").strip()
        if not text:
            continue
        words = [w.upper() for w in re.findall(r"[A-Za-z0-9]{2,8}", text)]
        if any(w in ("ALL", "LIST") for w in words) or text in ("/all", "/list", "الكل"):
            send_long(overview_text(state))
            continue
        if any(k in text for k in ("محفظ", "الحساب", "حسابي")) or text.lower() in ("/portfolio", "portfolio"):
            send_long(paper_portfolio_text())
            continue
        ticker = next((bases[w] for w in words if w in bases), None)
        suggestions = None
        fl = None
        try:                                    # توقعات الجلسة الجاية و5 و10 أيام (backtest/forecast_lookup.py)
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
                send_long(fl.stock_view(base, live, news_info) if fl else analyze_stock_text(ticker, state["stocks"][ticker]))
            except Exception as e:
                print("[سهم] فشل:", e)
                send_telegram(analyze_stock_text(ticker, state["stocks"][ticker]))
        elif suggestions:
            send_telegram("تقصد أنهي سهم؟ " + "، ".join(suggestions) + "\nاكتب الكود بالظبط (زي ABUK).")
        else:
            send_telegram("مش لاقي السهم ده في القايمة. اكتب كود السهم زي ABUK أو COMI، أو اسمه "
                          "(زي \"التجاري الدولي\" أو \"Eastern\")، أو all عشان تشوف حالة كل الأسهم.\n\n"
                          "الأكواد: " + ", ".join(bases))

    if offset != start_offset:
        with open(TG_OFFSET_FILE, "w") as f:
            f.write(str(offset))


# ============================================================
# التقرير اليومي التلقائي (من غير ما تكتب حاجة)
# ============================================================
def send_long(text, limit=3800):
    chunk = ""
    for line in text.split("\n"):
        if len(chunk) + len(line) + 1 > limit and chunk:
            send_telegram(chunk)
            chunk = ""
        chunk += line + "\n"
    if chunk.strip():
        send_telegram(chunk)


def collect_candidates(state):
    """الأسهم المرشحة للصعود: تأكيد 60% أو أكتر، ومن غير الأسهم الواقفة."""
    candidates = []
    for t in TICKERS:
        daily = state["stocks"][t]["daily"]
        if len(daily) < TREND_FILTER_WINDOW:
            continue
        price = daily[-1]
        o = compute_outlook(daily, price, False, False)
        # بنستبعد الأسهم اللي واقفة كتير (أكتر من 25% من الأيام سعرها ثابت)
        if o and o["tech"] >= 60 and o["flat_frac"] <= 0.25:
            candidates.append((o["tech"], o["p_up"], t.replace(".CA", ""), o, price))
    candidates.sort(key=lambda r: (-r[0], -r[1]))
    return candidates


def candidate_lines(candidates):
    if not candidates:
        return ["مفيش أسهم في ترند صاعد قوي دلوقتي."]
    lines = []
    # أقوى TOP_N أسهم بالتفصيل
    for tech, p_up, name, o, price in candidates[:TOP_N]:
        lines += [
            "",
            f"📈 {name} - آخر سعر {price:.2f}",
            f"✅ {o['tech_k']} من 5 مؤشرات فنية بتأيد الصعود",
            f"حركته المعتادة في يوم صعود: {o['up_low']:.2f} - {o['up_high']:.2f} جنيه",
            f"حركته المعتادة في يوم هبوط: {o['down_low']:.2f} - {o['down_high']:.2f} جنيه",
        ]
    # باقي الأسهم (كل EGX) في سطر واحد لكل سهم
    rest = candidates[TOP_N:]
    if rest:
        lines += ["", f"📋 باقي الأسهم في ترند صاعد ({len(rest)}):",
                  "الاسم السعر | مؤشرات | حركة صعود معتادة | حركة هبوط معتادة"]
        for tech, p_up, name, o, price in rest:
            lines.append(f"📈 {name} {price:.2f} | {o['tech_k']}/5 | "
                         f"{o['up_low']:.2f}-{o['up_high']:.2f} | "
                         f"{o['down_low']:.2f}-{o['down_high']:.2f}")
    return lines


def pick_scorecard(state, today):
    """نتيجة أسهم تقرير الصبح مقارنة بحركة النهاردة الفعلية والسوق كله.
    بيتسجل في meta عشان تتجمع حصيلة تراكمية تبيّن لو الترشيحات بتفرق فعلاً."""
    meta = state.setdefault("meta", {})
    picks = meta.get("morning_picks") or {}
    if picks.get("date") != today:
        return []
    chg = {}
    for t in TICKERS:
        st = state["stocks"][t]
        d, dt = st["daily"], st["dates"]
        if dt and dt[-1] == today and len(d) >= 2 and d[-2] > 0:
            chg[t.replace(".CA", "")] = (d[-1] / d[-2] - 1) * 100
    if not chg:
        return []

    def grp(names):
        v = [chg[n] for n in names if n in chg]
        up = sum(1 for x in v if x > 0)
        return len(v), up, (sum(v) / len(v) if v else 0.0)

    top_n, top_up, top_avg = grp(picks.get("top", []))
    all_n, all_up, all_avg = grp(picks.get("all", []))
    mk_n = len(chg)
    mk_up = sum(1 for x in chg.values() if x > 0)
    mk_avg = sum(chg.values()) / mk_n
    if all_n == 0:
        return []
    rec = {"date": today, "top_n": top_n, "top_up": top_up, "top_avg": round(top_avg, 3),
           "all_n": all_n, "all_up": all_up, "all_avg": round(all_avg, 3),
           "mkt_n": mk_n, "mkt_up": mk_up, "mkt_avg": round(mk_avg, 3)}
    hist = [r for r in meta.get("scorecard", []) if r.get("date") != today]
    if not FORCE_RUN:
        meta["scorecard"] = (hist + [rec])[-90:]
    hist = hist + [rec]

    lines = ["", "📝 نتيجة أسهم الصبح النهاردة (للحكم على الترشيحات):"]
    if top_n:
        lines.append(f"أقوى {top_n}: طلع {top_up} منهم | متوسط التغير {top_avg:+.2f}%")
    lines.append(f"كل الأسهم اللي في الترند: طلع {all_up} من {all_n} ({all_up / all_n * 100:.0f}%) "
                 f"| متوسط التغير {all_avg:+.2f}%")
    lines.append(f"السوق كله: طلع {mk_up / mk_n * 100:.0f}% من الأسهم | متوسط التغير {mk_avg:+.2f}%")
    if len(hist) >= 2:
        tn = sum(r["all_n"] for r in hist)
        tu = sum(r["all_up"] for r in hist)
        mk_rate = sum(r["mkt_up"] for r in hist) / sum(r["mkt_n"] for r in hist) * 100
        edge = sum(r["all_avg"] - r["mkt_avg"] for r in hist) / len(hist)
        lines.append(f"📈 الحصيلة بعد {len(hist)} يوم: الأسهم دي طلعت {tu / tn * 100:.0f}% من المرات "
                     f"مقابل {mk_rate:.0f}% للسوق | الفرق في المتوسط {edge:+.2f}% في اليوم")
    return lines


def build_daily_report(state, today):
    """تقرير نهاية الجلسة: كل الأسهم اللي ارتفعت + نتيجة أسهم الصبح + الأسهم في ترند صاعد."""
    movers = []  # (chg%, name, price)
    updated = 0  # عدد الأسهم اللي أسعارها اتحدّثت النهاردة
    for t in TICKERS:
        st = state["stocks"][t]
        daily, dates = st["daily"], st["dates"]
        # كل الأسهم اللي ليها قفلتين على الأقل (مش لازم 50 يوم) عشان ولا سهم طالع يتفوّت
        if bool(dates) and dates[-1] == today and len(daily) >= 2:
            updated += 1
            chg = (daily[-1] / daily[-2] - 1) * 100
            if chg > 0:
                movers.append((chg, t.replace(".CA", ""), daily[-1]))
    movers.sort(reverse=True)

    lines = [f"📊 تقرير نهاية اليوم - {today}", "",
             f"🔺 كل الأسهم اللي ارتفعت النهاردة ({len(movers)} من {updated}):"]
    if movers:
        lines += [f"{n} {c:+.1f}% ({p:.2f} جنيه)" for c, n, p in movers]
    else:
        lines.append("مفيش أسهم طلعت النهاردة (أو مفيش بيانات محدثة).")
    lines += pick_scorecard(state, today)
    lines += ["", "📈 الأسهم اللي في ترند صاعد دلوقتي (مبني على قفلة النهاردة):"]
    lines += candidate_lines(collect_candidates(state))
    lines += ["", "(وصف فني للحالة الحالية، مش توقع ولا توصية ولا ضمان)"]
    return "\n".join(lines)


def build_morning_report(state, today):
    """تقرير بداية الجلسة: الأسهم اللي في ترند صاعد من قفلة آخر جلسة."""
    lines = [f"🌅 تقرير بداية الجلسة - {today}",
             "(مبني على قفلة آخر جلسة)", "",
             "📈 الأسهم اللي في ترند صاعد دلوقتي:"]
    lines += candidate_lines(collect_candidates(state))
    lines += ["", "(وصف فني للحالة الحالية، مش توقع ولا توصية ولا ضمان)"]
    return "\n".join(lines)


def maybe_send_morning_report(state):
    """بيتبعت مرة واحدة في اليوم، قبل ما أسعار النهاردة تتحدّث (عشان البيانات
    تبقى قفلة آخر جلسة)."""
    cairo = datetime.now(ZoneInfo("Africa/Cairo"))
    today = cairo.strftime("%Y-%m-%d")
    meta = state.setdefault("meta", {})
    if not FORCE_RUN:
        if cairo.weekday() not in {6, 0, 1, 2, 3}:
            return
        if not (MORNING_REPORT_FROM_HOUR <= cairo.hour < MORNING_REPORT_TO_HOUR):
            return
        if meta.get("morning_date") == today:
            return
    send_long(build_morning_report(state, today))
    if not FORCE_RUN:
        meta["morning_date"] = today
        # بنسجل أسهم الصبح عشان تقرير نهاية اليوم يقارنها بحركة النهاردة الفعلية
        cands = collect_candidates(state)
        names = [c[2] for c in cands]
        meta["morning_picks"] = {"date": today, "top": names[:TOP_N], "all": names}


def maybe_send_daily_report(state):
    cairo = datetime.now(ZoneInfo("Africa/Cairo"))
    today = cairo.strftime("%Y-%m-%d")
    meta = state.setdefault("meta", {})
    if not FORCE_RUN:
        if cairo.weekday() not in {6, 0, 1, 2, 3}:      # أيام التداول بس
            return
        if (cairo.hour, cairo.minute) < DAILY_REPORT_AFTER:
            return
        if meta.get("report_date") == today:
            return
        # لو مفيش ولا سهم اتحدّث النهاردة (إجازة مثلاً) متبعتش تقرير قديم
        if not any(state["stocks"][t]["dates"] and state["stocks"][t]["dates"][-1] == today
                   for t in TICKERS):
            return
    send_long(build_daily_report(state, today))
    if not FORCE_RUN:
        meta["report_date"] = today


def handle_jumps(state):
    jumps = list(JUMP_LOG)
    if not jumps:
        return
    today = datetime.now(ZoneInfo("Africa/Cairo")).strftime("%Y-%m-%d")
    limit = max(3, int(len(TICKERS) * JUMP_SYSTEMIC_FRACTION))
    short = lambda t: t.replace(".CA", "")

    # قفزات كتير مرة واحدة = غالبًا مصدر الأسعار بايظ: متعدلش أي تاريخ
    if len(jumps) > limit:
        for j in jumps:
            state["stocks"][j["ticker"]].pop("pending_jump", None)
        print(f"[قفزات كتير] {len(jumps)} سهم - غالبًا مشكلة في مصدر الأسعار")
        detail = []
        for j in jumps[:12]:
            snip = f" | {j['snip'][-50:]}" if j.get("snip") else ""
            detail.append(f"{short(j['ticker'])}: {j['prev']:.2f} → {j['price']:.2f} ({j['src']}{snip})")
        send_long(f"🚨 قفزات سعر غريبة في {len(jumps)} سهم في نفس الـ run - غالبًا مشكلة في "
                  f"مصدر الأسعار مش في الأسهم. تجاهلتهم كلهم ومعدّلتش أي تاريخ، "
                  f"وأسعارهم هتفضل قديمة لحد ما تتحل.\n"
                  f"المصدر والجزء المقروء من الصفحة لأول {len(detail)} سهم:\n" + "\n".join(detail))
        return

    confirmed, waiting = [], []
    for j in jumps:
        st = state["stocks"][j["ticker"]]
        pend = st.get("pending_jump")
        if pend and pend["count"] >= JUMP_CONFIRM_RUNS:
            ratio = j["price"] / j["prev"]
            st["daily"] = [x * ratio for x in st["daily"]]
            st.pop("pending_jump", None)
            update_daily(st, j["price"])
            confirmed.append(f"{short(j['ticker'])}: {j['prev']:.2f} → {j['price']:.2f} (نسبة {ratio:.3f})")
        elif st.get("spike_warned_on") != today:
            st["spike_warned_on"] = today
            waiting.append(f"{short(j['ticker'])}: {j['prev']:.2f} → {j['price']:.2f}")
    if confirmed:
        send_telegram("🔄 السعر ثبت على مستوى جديد في أكتر من run، فعدّلت التاريخ وكملت "
                      "(غالبًا تقسيم أو أسهم مجانية - راجعهم لو مش متوقعين):\n" + "\n".join(confirmed))
    if waiting:
        send_telegram("⚠️ قفزات سعر غريبة اتجاهلتها مؤقتًا. لو السعر ثبت على نفس المستوى في الـ run "
                      "الجاي هعدّل التاريخ تلقائيًا. راجعهم على Mubasher:\n" + "\n".join(waiting))


# ============================================================
# MAIN
# ============================================================
def main():
    state = load_state()
    # الرد على أسئلتك بيتم في commands.yml (كل 5 دقايق) مش هنا، عشان الرد ميتأخرش
    maybe_send_morning_report(state)  # قبل تحديث أسعار النهاردة

    if not (is_market_open_now() or needs_close_catchup(state)) and not FORCE_RUN:
        print("السوق مقفول دلوقتي (برة مواعيد EGX) - مفيش فحص")
        maybe_send_daily_report(state)  # لو الـ run جه بعد القفل وفيه تقرير النهاردة لسه
        save_state(state)
        return

    results = []
    JUMP_LOG.clear()

    for ticker in TICKERS:
        print(f"\n[{ticker}]")
        result = process_stock(ticker, state["stocks"][ticker])
        if result:
            results.append(result)
        time.sleep(0.5)  # تهدئة بسيطة بين الطلبات

    handle_jumps(state)

    alerts = [r for r in results if r["signal"] != "INIT"]
    inits = [r for r in results if r["signal"] == "INIT"]

    # رسالة واحدة بس للأسهم الجديدة بدل رسالة لكل سهم
    if inits:
        def names(status):
            return ", ".join(r["ticker"].replace(".CA", "") for r in inits if r["status"] == status) or "-"
        send_long(
            f"✅ اتضاف {len(inits)} سهم للمراقبة (من غير تنبيهات أولية)\n"
            f"📈 ترند صاعد دلوقتي: {names('ترند صاعد')}\n"
            f"📉 ترند منكسر: {names('ترند منكسر')}\n"
            f"➖ محايد: {names('محايد')}\n\n"
            f"من هنا هتوصلك تنبيهات بس لما الإشارة تتغير."
        )

    # أسهم لسه ماجمعتش 50 يوم (مثلاً yfinance مش مغطيها) - تحذير مرة واحدة
    meta = state.setdefault("meta", {})
    warned = set(meta.get("short_warned", []))
    short = [t for t in TICKERS
             if len(state["stocks"][t]["daily"]) < TREND_FILTER_WINDOW and t not in warned]
    if short:
        send_long("⚠️ الأسهم دي مفيش ليها تاريخ كفاية من yfinance، هتتأخر لحد ما تجمع 50 يوم: "
                      + ", ".join(t.replace(".CA", "") for t in short))
        meta["short_warned"] = sorted(warned | set(short))

    if len(alerts) > ALERT_DIGEST_THRESHOLD:
        # أسهم كتير اتغيرت مرة واحدة: رسالة واحدة مختصرة بدل رسايل كتير
        lines = []
        for a in alerts:
            icon = "📈" if a["signal"] == "BUY" else "📉"
            label = "بداية ترند صاعد" if a["signal"] == "BUY" else "الترند اتكسر"
            lines.append(f"{icon} {a['ticker'].replace('.CA', '')} - {label} | "
                         f"{a['price']:.2f} (SMA50: {a['sma50']:.2f})")
        send_telegram(f"🔔 {len(alerts)} إشارة جديدة\n\n" + "\n".join(lines) +
                      "\n\nاكتب كود أي سهم (زي ABUK) عشان تاخد تحليله كامل.\n"
                      "⚠️ ده تنبيه بس - القرار ليك.")
        alerts_to_send = []
    else:
        alerts_to_send = alerts

    for a in alerts_to_send:
        icon = "📈" if a["signal"] == "BUY" else "📉"
        label = "بداية ترند صاعد" if a["signal"] == "BUY" else "الترند اتكسر"
        message = (
            f"{icon} {a['ticker'].replace('.CA', '')} - {label}\n"
            f"السعر: {a['price']:.2f} جنيه\n"
            f"المتوسط 20 يوم: {a['sma20']:.2f}  |  المتوسط 50 يوم: {a['sma50']:.2f}\n\n"
            f"{a['explanation']}\n\n"
            f"{format_outlook(a.get('outlook'))}"
            f"⚠️ ده تنبيه بس - القرار وتنفيذه في حسابك الحقيقي ليك."
        )
        send_telegram(message)

    if not alerts:
        print("\nمفيش تغيير في أي إشارة النهاردة - مفيش تنبيهات.")

    maybe_send_daily_report(state)
    save_state(state)


if __name__ == "__main__":
    import sys
    if "--commands" in sys.argv:
        # --poll N: يفضل شغال N ثانية ويسأل تليجرام كل ~15 ثانية، فالرد بيجي في ثواني بدل ما يستنى cron بتاع
        # GitHub (اللي بيتأخر ساعات). من غير --poll: مرة واحدة زي الأول.
        poll = 0
        if "--poll" in sys.argv:
            try:
                poll = int(sys.argv[sys.argv.index("--poll") + 1])
            except (ValueError, IndexError):
                poll = 0
        state = load_state()               # من غير save_state: state.json مبيتغيرش
        handle_telegram_commands(state)
        end = time.time() + poll
        while time.time() < end:
            time.sleep(15)
            try:
                handle_telegram_commands(state)
            except Exception as e:
                print("[تليجرام] خطأ في الدورة:", e)
    else:
        main()
