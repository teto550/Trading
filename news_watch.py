#!/usr/bin/env python3
"""
مراقبة الأخبار 24 ساعة + تأكيد الأسهم المرتبطة بعد القفل. بيشتغل كل ~30 دقيقة من GitHub Actions (news_watch.yml)
وبيخلص في دقايق (مش job شغال على طول).

كل تشغيلة:
  1) أخبار السوق (عربي + إنجليزي): الفايدة، الدولار، التضخم، البورصة.
  2) أخبار الأسهم: الأسهم المهمة (المحفظة التجريبية + توقعات البوت) كل مرة، والباقي بالدور (~20 سهم كل مرة)
     عشان Google News ميرفضش الطلبات (429).
  3) كل خبر جديد بيتقيّم: Gemini لو مفتاحه شغال، وإلا بالكلمات المفتاحية. الخبر بيتبعت بس لو فيه حدث حقيقي
     (أرباح/خسائر/توزيعات/صفقة/عقد/غرامة/قضية...) مش مجرد "السهم ارتفع".
  4) بعد قفل الجلسة: لو سهم "قايد" اتحرك جامد، بيقولك على الأسهم اللي تاريخيًا بتتحرك وراه الجلسة الجاية
     (من signals/leadlag.json)، ونفس الكلام لو الدولار/البترول/الدهب اتحركوا جامد (السيناريوهات).
  5) كل تنبيه بيتسجل (news/alerts_log.json) وبيتقيّم بعد الجلسة اللي بعده.
  6) بعد القفل (~3 العصر): رسالة 📋 نتيجة أخبار النهارده: قلنا هيطلع/هينزل، وطلع/نزل فعلًا (حركة السهم نفسه)،
     وتحتها عدّاد من أول يوم. نفس الخبر في كذا عنوان بيتحسب مرة واحدة.

⚠️ التنبيه احتمال مش ضمان. مفيش بيع ولا شرا هنا، تنبيهات بس.
NEWS_DRY_RUN=true → بيطبع الرسالة بدل ما يبعتها.
"""
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "backtest"))

TZ = ZoneInfo("Africa/Cairo")
STATE = os.path.join(HERE, "news", "watch_state.json")
LOG = os.path.join(HERE, "news", "alerts_log.json")
SENT_LL = os.path.join(HERE, "signals", "leadlag_sent.json")
ACCOUNT = os.path.join(HERE, "signals", "account.json")
PREDS = os.path.join(HERE, "signals", "predictions.json")
DRY = os.environ.get("NEWS_DRY_RUN", "false").lower() == "true"
PER_RUN = int(os.environ.get("NEWS_PER_RUN", "20"))
MAX_ITEMS = 8
MAX_AGE_H = 24
TRADING_DAYS = {6, 0, 1, 2, 3}
SESSION_END = (14, 50)          # بعد القفل + تأخير TradingView 15 دقيقة
# الأسهم المرتبطة: up = نبعت بس لما القايد يطلع. الاختبار على 2025-2026 ماحسمش إن النزول أوحش
# (2026 لوحدها أوحش، ومن 7/2025 أحسن)، فالافتراضي الاتنين، والزوج اللي يفشل في الحقيقي بيتسكت لوحده.
LL_DIRS = os.environ.get("LEADLAG_DIRECTIONS", "both")    # up | both
LL_MUTE_N, LL_MUTE_HIT = 3, 0.34    # زوج اتقيّم 3 مرات+ وصح أقل من الثلث في الحقيقي → بيتسكت
LL_LIVE_MARGIN = 1.0                # أثناء الجلسة: القايد لازم يعدّي حده بنقطة زيادة (الحركة ممكن تهدى قبل القفل)
HEARTBEAT_AT = (15, 0)          # رسالة نتيجة أخبار اليوم 📋 مرة كل يوم تداول بعد القفل
RESULT_GIVEUP = (18, 0)         # لو الأسعار مجتش لحد دلوقتي بنقول كده بدل ما نسكت
FLAT = 0.5                      # السهم اتحرك أقل من كده (%) = "فضل مكانه"
HEARTBEAT = os.environ.get("NEWS_HEARTBEAT", "true").lower() == "true"
BAD_AR = {"مباشر", "مباشر مصر", "البورصة"}

MARKET_QUERIES = [
    ("البورصة المصرية", "ar"),
    ("البنك المركزي المصري أسعار الفائدة", "ar"),
    ("سعر الدولار في البنوك المصرية", "ar"),
    ("Egyptian Exchange EGX30", "en"),
    ("Central Bank of Egypt interest rate", "en"),
]
# أحداث حقيقية (مش مجرد حركة سعر). من غيرها خبر السهم مبيتبعتش.
EVENT = ["أرباح", "خسائر", "خسارة", "توزيع", "توزيعات", "كوبون", "استحواذ", "صفقة", "عقد", "تعاقد", "ترسية",
         "زيادة رأس المال", "زيادة رأسمال", "تجزئة", "أسهم مجانية", "اكتتاب", "طرح", "دمج", "اندماج",
         "غرامة", "قضية", "حجز", "إفلاس", "تعثر", "شطب", "إيقاف", "وقف التداول", "عقوبات", "تحقيق",
         "مذكرة تفاهم", "شراكة", "توسعات", "مصنع جديد", "عرض شراء", "القوائم المالية", "نتائج أعمال",
         "profit", "loss", "dividend", "acquisition", "acquire", "merger", "stake", "contract", "deal",
         "capital increase", "rights issue", "stock split", "bonus shares", "ipo", "delist", "suspend",
         "fine", "lawsuit", "probe", "investigation", "bankruptcy", "default", "upgrade", "downgrade",
         "results", "earnings", "revenue", "partnership", "tender offer", "expansion"]
MACRO_RULES = [   # (regex, اتجاه أثره على السوق، القايد الاقتصادي اللي بيتربط بيه)
    (r"خفض (أسعار )?الفائدة|يخفض (أسعار )?الفائدة|rate cut|cuts? (interest )?rates?", 1, None),
    (r"رفع (أسعار )?الفائدة|يرفع (أسعار )?الفائدة|rate hike|raises? (interest )?rates?", -1, None),
    (r"تثبيت (أسعار )?الفائدة|holds? (interest )?rates?|keeps? rates", 0, None),
    (r"تعويم|خفض قيمة الجنيه|devaluation|float(s|ing)? the pound", 0, "@usd"),
    (r"(ارتفاع|قفزة|صعود) (سعر )?الدولار|الجنيه (يتراجع|يهبط|ينخفض)|pound (falls|weakens|slides)", 0, "@usd"),
    (r"التضخم|inflation", 0, None),
    (r"صندوق النقد|IMF", 0, None),
    (r"برنت|أسعار النفط|oil prices|brent", 0, "@brent"),
]
AR_DAY = {6: "الأحد", 0: "الاتنين", 1: "التلات", 2: "الأربع", 3: "الخميس", 4: "الجمعة", 5: "السبت"}


def now():
    return datetime.now(TZ)


def _load(path, default):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)


def send(text):
    if DRY:
        print("----- [DRY RUN] رسالة تليجرام -----\n" + text + "\n-----")
        return
    import monitor_once as mo
    mo.send_long(text) if hasattr(mo, "send_long") else mo.send_telegram(text)


def key_of(title):
    return re.sub(r"\W+", "", title.lower())[:70]


def next_session(d):
    d = d + timedelta(days=1)
    while d.weekday() not in TRADING_DAYS:
        d += timedelta(days=1)
    return d


# ============================================================
# الأسهم اللي هندور على أخبارها
# ============================================================
def tickers_all():
    import monitor_once as mo
    return [t.replace(".CA", "") for t in mo.load_tickers()]


def priority_tickers():
    out = list(_load(ACCOUNT, {}).get("pos", {}).keys())
    days = _load(PREDS, {}).get("days", {})
    if days:
        out += days[sorted(days)[-1]]
    return list(dict.fromkeys(out))


def pick_batch(all_t, prio, state):
    rest = [t for t in all_t if t not in prio]
    cur = state.get("cursor", 0) % max(len(rest), 1)
    n = max(PER_RUN - len(prio), 5)
    batch = (rest[cur:] + rest[:cur])[:n]
    state["cursor"] = (cur + n) % max(len(rest), 1)
    return prio + batch


# ============================================================
# الجلب
# ============================================================
class RateLimited(Exception):
    pass


PROVIDER = {"name": "google"}      # بيتحول لـ bing لو Google رفض (429) في نفس التشغيلة


def _clean_title(title, src):
    if src and title.endswith(" - " + src):
        title = title[: -len(src) - 3]
    return title.strip()


def _bing(query, lang, t_now):
    import requests
    import news as nw
    from urllib.parse import quote
    loc = "setlang=ar&cc=EG" if lang == "ar" else "setlang=en&cc=EG"
    r = requests.get(f"https://www.bing.com/news/search?q={quote(query)}&format=rss&{loc}", headers=nw.UA, timeout=15)
    if r.status_code == 429:
        raise RateLimited()
    r.raise_for_status()
    return nw.parse_rss(r.text, t_now.astimezone(timezone.utc), window_days=2)


def rss(query, lang, t_now):
    """عناوين آخر يوم: Google News، ولو رفض (429) بنكمّل التشغيلة من Bing News."""
    import requests
    import news as nw
    if PROVIDER["name"] == "google":
        try:
            items = nw._rss(f"{query} when:1d", lang, t_now.astimezone(timezone.utc))
            return [(_clean_title(t, s), s, a) for t, s, a in items]
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 429:
                raise
            print("[news_watch] Google News رفض (429)، هكمّل من Bing News")
            PROVIDER["name"] = "bing"
    items = _bing(query, lang, t_now)
    return [(_clean_title(t, s), s, a) for t, s, a in items]


def stock_queries(t, nm):
    qs = []
    ar = (nm.get("ar") or "").strip()
    if ar and ar not in BAD_AR and len(ar) >= 3:
        qs.append((f"\"{ar}\"", "ar"))
    if nm.get("en"):
        en = re.sub(r"\b(S\.?A\.?E\.?|Co\.?|Company|Ltd\.?|\(Egypt\)|Egypt)\b", "", nm["en"], flags=re.I).strip(" ,.-")
        if en:
            qs.append((f"\"{en}\" Egypt", "en"))
    return qs


def fetch(tickers, names, t_now):
    """بيرجّع (market_items, {ticker: items}, notes). items = [(title, src, age_days)]."""
    import news as nw
    notes = []
    market, per = [], {}
    limited = False
    for q, lang in MARKET_QUERIES:
        try:
            market += rss(q, lang, t_now)
        except RateLimited:
            limited = True
            break
        except Exception as e:  # noqa: BLE001
            print(f"[news_watch] {q}: {str(e)[:100]}")
        time.sleep(1.0)
    for t in tickers:
        if limited:
            break
        nm = names.get(t, {})
        if nm.get("ar") in BAD_AR:
            nm = {**nm, "ar": None}
        items = []
        for q, lang in stock_queries(t, nm):
            try:
                for it in rss(q, lang, t_now):
                    if nw.relevant(it[0], t, nm):
                        items.append(it)
            except RateLimited:
                limited = True
                break
            except Exception as e:  # noqa: BLE001
                print(f"[news_watch] {t}: {str(e)[:100]}")
            time.sleep(1.2)
        if items:
            per[t] = items
    if limited:
        notes.append("Google News و Bing رفضوا طلبات كتير (429)، فالأسهم اللي مالحقتش هتتشاف في التشغيلة الجاية.")
        print("[news_watch] 429 من مصادر الأخبار، وقفت الجلب للتشغيلة دي")
    return market, per, notes


# ============================================================
# التقييم
# ============================================================
def kw_score(title):
    import news as nw
    tl = title.lower()
    pos = sum(1 for k in nw.POS if k.lower() in tl)
    neg = sum(1 for k in nw.NEG if k.lower() in tl)
    ev = any(k.lower() in tl for k in EVENT)
    return pos - neg, ev


GEMINI = {"last": None}


def assess_new(per_new, names):
    """{ticker: [(title, src, age)]} → {ticker: [(item, sent, why, how)]} للأخبار اللي تستاهل تتبعت."""
    import news as nw
    verdict, how = {}, "بالكلمات"
    if os.environ.get("GEMINI_API_KEY") and per_new and not GEMINI.get("off"):
        try:
            verdict = nw.assess(per_new, names)
            how = "Gemini"
            GEMINI["last"] = "ok"
        except Exception as e:  # noqa: BLE001
            GEMINI["last"] = "fail"
            if re.search(r"402|RESOURCE_EXHAUSTED|quota|credit|billing", str(e), re.I):
                GEMINI["billing"] = True
            print(f"[news_watch] Gemini فشل، هستخدم الكلمات: {str(e)[:120]}")
            verdict = {}
    out = {}
    for t, items in per_new.items():
        keep = []
        for i, it in enumerate(items):
            sc, ev = kw_score(it[0])
            v = verdict.get(t)
            if v and v[2] == i and v[0] in ("إيجابي", "سلبي") and ev:
                keep.append((it, v[0], v[1], "Gemini"))
            elif ev and sc != 0 and not v:
                keep.append((it, "إيجابي" if sc > 0 else "سلبي", "", "بالكلمات"))
        if keep:
            out[t] = keep
    return out, how


EGYPT = r"مصر|المصري|المصرية|البورصة|الجنيه|egypt|egyptian|\begx|\bcbe\b|cairo"
SPECULATIVE = r"توقعات|توقع|يتوقع|احتمال|مخاوف|ترقب|هل |expect|could|may |might|forecast|poll"


def macro_tags(title):
    if re.search(SPECULATIVE, title, re.I):
        return []                                  # توقعات ومخاوف مش قرار حصل
    if not re.search(EGYPT, title, re.I):
        return []                                  # خبر عن بلد تانية (الفيدرالي الأمريكي مثلاً)
    foreign = re.search(r"الفيدرالي|المركزي الأوروبي|المركزي الأمريكي|\bfed\b|federal reserve|\becb\b", title, re.I)
    tags = []
    for k, (rx, d, lead) in enumerate(MACRO_RULES):
        if foreign and k < 3:
            continue                               # قرار فايدة لبنك مركزي تاني مش المصري
        if re.search(rx, title, re.I):
            tags.append((d, lead))
    return tags


# ============================================================
# تقييم التنبيهات اللي فاتت (عشان تعرف دقتها بجد)
# ============================================================
def score_log(log):
    """بيقيّم كل تنبيه بعائد السهم فوق متوسط السوق في الجلسة اللي بعده (أو الجلستين لو الزوج lag 2)."""
    import egxdata
    bars = egxdata.load_bars()
    days = sorted(bars)

    def one(day, t):
        row = bars[day].get(t)
        if not row or not row[5]:
            return None
        ch = sorted(v[3] / v[5] - 1 for v in bars[day].values() if v[5])
        return row[3] / row[5] - 1, (ch[len(ch) // 2] if ch else 0.0)

    for a in log:
        if a.get("res") is not None or not a.get("t") or not a.get("dir"):
            continue
        at = datetime.fromisoformat(a["at"])
        d0 = at.date()
        if at.weekday() in TRADING_DAYS and (at.hour, at.minute) < (10, 0):
            target = d0
        else:
            target = next_session(d0)
        tgt = target.isoformat()
        if tgt not in bars:
            if days and tgt < days[-1]:
                a["res"] = "na"          # الجلسة دي مش متسجلة
            continue
        sess = [tgt]
        if int(a.get("lag") or 1) == 2:
            later = [d for d in days if d > tgt]
            if not later:
                continue                 # لسه الجلسة التانية مجتش
            sess.append(later[0])
        rs = [one(d, a["t"]) for d in sess]
        if any(x is None for x in rs):
            a["res"] = "na"
            continue
        r = math.prod(1 + x[0] for x in rs) - 1
        med = math.prod(1 + x[1] for x in rs) - 1
        ex = r - med
        a["ret"] = round(r * 100, 2)
        a["excess"] = round(ex * 100, 2)
        a["res"] = "ok" if ex * a["dir"] > 0 else "no"
    return log


def pair_record(log):
    """{القايد>التابع: (اتقيّم, صح)} من التنبيهات الحقيقية اللي فاتت."""
    rec = {}
    for a in log:
        if a.get("kind") != "leadlag" or a.get("res") not in ("ok", "no"):
            continue
        k = a.get("pair") or f"{str(a.get('why', '')).split(' ')[0]}>{a.get('t')}"
        n, ok = rec.get(k, (0, 0))
        rec[k] = (n + 1, ok + (a["res"] == "ok"))
    return rec


def honest_hit(p, prior=12):
    """نسبة الاختبار بتبالغ لما العينة صغيرة (16 مرة بس مثلاً): بنقرّبها ناحية 50% بوزن 12 مرة وهمية.
    على فترة محدش شافها الأزواج القوية جابت 56-65%، وده قريب من الناتج هنا."""
    n = float(p.get("n_test") or 0)
    return (p["hit_test"] * n + 50.0 * prior) / (n + prior)


def muted(rec, k):
    n, ok = rec.get(k, (0, 0))
    return n >= LL_MUTE_N and ok / n < LL_MUTE_HIT


def settle_news(log, bars):
    """بيسجّل على كل خبر سهم: جلسته (day) وحركة السهم نفسه فيها % (move)، مش مقارنة بالسوق.
    الجلسة = أول جلسة فعلية بعد الخبر (أو نفس اليوم لو الخبر قبل 10 الصبح)، فإجازات البورصة محسوبة."""
    days = sorted(bars)
    for a in log:
        if a.get("kind") != "news" or not a.get("t") or not a.get("dir") or a.get("day"):
            continue
        at = datetime.fromisoformat(a["at"])
        base = at.date() if (at.hour, at.minute) < (10, 0) else at.date() + timedelta(days=1)
        day = next((d for d in days if d >= base.isoformat()), None)
        if not day:
            continue                     # جلسته لسه مجتش
        row = bars[day].get(a["t"])
        a["day"] = day
        a["move"] = round((row[3] / row[5] - 1) * 100, 2) if row and row[3] and row[5] else None   # None = ماتداولش
    return log


def news_results(log):
    """نتيجة كل خبر مرة واحدة: نفس السهم ونفس الاتجاه في نفس الجلسة = خبر واحد مهما كان عدد العناوين."""
    out = {}
    for a in log:
        if a.get("kind") == "news" and a.get("day"):
            mv = a.get("move")
            st = "none" if mv is None else "flat" if abs(mv) < FLAT else "ok" if mv * a["dir"] > 0 else "no"
            out.setdefault((a["day"], a["t"], a["dir"]), {"day": a["day"], "t": a["t"], "dir": a["dir"], "move": mv, "st": st})
    return list(out.values())


def count_text(rows, icons=False):
    n = {k: sum(1 for x in rows if x["st"] == k) for k in ("ok", "no", "flat")}
    parts = [("✅ " if icons else "") + f"{n['ok']} صح" if n["ok"] or icons else "",
             ("❌ " if icons else "") + f"{n['no']} غلط" if n["no"] or icons else "",
             ("➖ " if icons else "") + f"{n['flat']} {'ماتحركش' if n['flat'] == 1 else 'ماتحركوش'}" if n["flat"] or icons else ""]
    return "، ".join(p for p in parts if p)


def result_line(x):
    import paper_account as pa
    nm, said = pa.company_name(x["t"]), "هيطلع" if x["dir"] > 0 else "هينزل"
    if x["st"] == "none":
        return f"⏸ {nm}: قلنا {said}، وماتداولش النهارده"
    if x["st"] == "flat":
        return f"➖ {nm}: قلنا {said}، وفضل مكانه"
    did = "طلع" if x["move"] > 0 else "نزل"
    return f"{'✅' if x['st'] == 'ok' else '❌'} {nm}: قلنا {said}، و{did} {abs(x['move']):.1f}%"


def accuracy_line(log, kind):
    if kind == "news":
        done = [x for x in news_results(log) if x["st"] != "none"]
        return (f"📊 أخبار الأسهم اللي فاتت ({len(done)} خبر): {count_text(done)}." if done
                else "📊 لسه مفيش أخبار نتيجتها ظهرت.")
    done = [a for a in log if a.get("kind") == kind and a.get("res") in ("ok", "no")]
    if len(done) < 5:
        return f"📊 لسه بنقيس دقة تنبيهات الأسهم المرتبطة (اتقيّم {len(done)} لحد دلوقتي)."
    ok = sum(1 for a in done if a["res"] == "ok")
    return (f"📊 تنبيهات الأسهم المرتبطة اللي فاتت: الاتجاه (فوق/تحت السوق) "
            f"صح {ok} من {len(done)} ({100 * ok / len(done):.0f}%).")


# ============================================================
# الأسهم المرتبطة بعد القفل + السيناريوهات
# ============================================================
def leadlag_lines(ll, snap, t_now, sent, log, sess_date, live=False):
    """تنبيهات القايد اللي اتحرك جامد في آخر جلسة (sess_date). live=True: أثناء الجلسة (من movers_live)."""
    if not ll or not snap:
        return []
    done = set(sent.get(sess_date, []))
    rec = pair_record(log)
    lines = []
    nxt = next_session(datetime.fromisoformat(sess_date).date())
    by_leader = {}
    for p in ll.get("pairs", []):
        by_leader.setdefault(p["leader"], []).append(p)
    for leader, ps in by_leader.items():
        s = snap.get(leader)
        if not s or s.get("date") != sess_date or s.get("chg") is None:
            continue
        chg = float(s["chg"])
        thr = ps[0]["thr"] + (LL_LIVE_MARGIN if live else 0.0)
        if abs(chg) < thr or (LL_DIRS == "up" and chg < 0):
            continue
        fl = []
        for p in ps:
            k = f"{leader}>{p['follower']}"
            if k in done:
                continue
            if muted(rec, k):
                print(f"[leadlag] {k} متسكت: صح {rec[k][1]} من {rec[k][0]} في الحقيقي")
                continue
            done.add(k)
            d = (1 if chg > 0 else -1) * (1 if p["dir"] == "same" else -1)
            fl.append((p, d))
            log.append({"kind": "leadlag", "at": t_now.isoformat(), "t": p["follower"], "dir": d,
                        "why": f"{leader} {chg:+.1f}%", "pair": k, "lag": int(p["lag"]), "res": None})
        if not fl:
            continue
        when_txt = "لحد دلوقتي (الجلسة لسه شغالة، الحركة ممكن تتغير قبل القفل)" if live else f"في جلسة {sess_date}"
        lines.append(f"{'🟢' if chg > 0 else '🔴'} {leader} {'طالع' if chg > 0 else 'نازل'} {abs(chg):.1f}% {when_txt}:")
        for p, d in fl:
            when = "الجلسة الجاية" if p["lag"] == 1 else "في الجلستين الجايين"
            lines.append(f"   ← {p['follower']} ممكن {'يطلع' if d > 0 else 'ينزل'} {'فوق' if d > 0 else 'تحت'} السوق {when} "
                         f"({AR_DAY[nxt.weekday()]}): نسبة نجاح متوقعة حوالي {honest_hit(p):.0f}% "
                         f"(حصل {p['hit_test']:.0f}% من {p['n_test']} مرة في الاختبار، متوسط {p['avg_test']:.1f}%)")
    sent[sess_date] = sorted(done)
    return lines


def macro_moves():
    """آخر تغير يومي للدولار/برنت/الدهب من Yahoo. {'@usd': (chg%, date)}."""
    import leadlag as lm
    out = {}
    try:
        import yfinance as yf
    except ImportError:
        return out
    for key, (tk, _thr, _ar) in lm.MACRO.items():
        try:
            h = yf.Ticker(tk).history(period="10d", interval="1d")
            c = h["Close"].dropna()
            if len(c) >= 2:
                out["@" + key] = ((c.iloc[-1] / c.iloc[-2] - 1) * 100, str(c.index[-1].date()))
        except Exception as e:  # noqa: BLE001
            print(f"[news_watch] macro {tk}: {str(e)[:80]}")
    return out


def scenario_lines(ll, moves, t_now, sent, log):
    import leadlag as lm
    if not ll or not moves:
        return []
    lines = []
    for leader, (chg, day) in moves.items():
        ps = [p for p in ll.get("macro", []) if p["leader"] == leader]
        if not ps or abs(chg) < ps[0]["thr"]:
            continue
        k = f"{leader}@{day}"
        if k in sent.get("_macro", []):
            continue
        sent.setdefault("_macro", []).append(k)
        sent["_macro"] = sent["_macro"][-40:]
        ar = lm.MACRO[leader[1:]][2]
        lines.append(f"🌍 سيناريو: {ar} {'طلع' if chg > 0 else 'نزل'} {abs(chg):.1f}% ({day}):")
        for p in ps:
            d = (1 if chg > 0 else -1) * (1 if p["dir"] == "same" else -1)
            log.append({"kind": "leadlag", "at": t_now.isoformat(), "t": p["follower"], "dir": d,
                        "why": f"{leader} {chg:+.1f}%", "res": None})
            lines.append(f"   ← {p['follower']} ممكن {'يطلع' if d > 0 else 'ينزل'} {'فوق' if d > 0 else 'تحت'} السوق: "
                         f"حصل {p['hit_test']:.0f}% من {p['n_test']} مرة في الاختبار")
    return lines


# ============================================================
def day_stats(state, t_now, checked, run=True):
    """عدّاد اليوم (بتوقيت القاهرة): كام تشغيلة وكام عنوان جديد اتفحص."""
    today = t_now.date().isoformat()
    d = state.get("day") or {}
    if d.get("date") != today:
        d = {"date": today, "runs": 0, "checked": 0, "google": 0, "bing": 0}
    if run:
        d["runs"] += 1
        d["checked"] += checked
        d[PROVIDER["name"]] = d.get(PROVIDER["name"], 0) + 1
    state["day"] = d
    return d


def bars_with_today(bars, snap, t_now):
    """أرشيف الجلسات + جلسة النهارده من TradingView بعد القفل (الأرشيف نفسه بيتسجل بعدها بشوية)."""
    today = t_now.date().isoformat()
    dates = [v.get("date") for v in (snap or {}).values() if v.get("date")]
    if today in bars or not dates or max(set(dates), key=dates.count) != today or (t_now.hour, t_now.minute) < SESSION_END:
        return bars
    return {**bars, today: {t: [v.get("open"), v.get("high"), v.get("low"), v.get("close"), v.get("volume"), v.get("prev")]
                            for t, v in snap.items() if v.get("date") == today}}


def results_text(state, log, bars, snap, t_now):
    """رسالة آخر اليوم 📋: كل خبر قلنا عليه إيه وحصل إيه + العدّاد. None لو مش وقتها أو البورصة إجازة."""
    if not HEARTBEAT or t_now.weekday() not in TRADING_DAYS or (t_now.hour, t_now.minute) < HEARTBEAT_AT:
        return None
    today = t_now.date().isoformat()
    if state.get("hb_sent") == today:
        return None
    label = f"{AR_DAY[t_now.weekday()]} {t_now.day}-{t_now.month}"
    if today not in bars:
        if snap or (t_now.hour, t_now.minute) < RESULT_GIVEUP:
            return None                  # إجازة، أو الأسعار لسه مجتش: التشغيلة الجاية هتجرب تاني
        return f"📋 {label}: معرفتش أجيب أسعار القفل النهارده، فنتيجة الأخبار هتتحسب لما الأسعار ترجع."
    res = news_results(log)
    rows = [x for x in res if x["day"] == today]
    if not rows:
        return f"📋 {label}: مفيش أخبار أسهم نتيجتها النهارده. البوت شغال عادي."
    order = {"ok": 0, "no": 1, "flat": 2, "none": 3}
    rows.sort(key=lambda x: (order[x["st"]], -abs(x["move"] or 0)))
    lines = [f"📋 نتيجة أخبار النهارده ({label})", ""] + [result_line(x) for x in rows]
    done = [x for x in res if x["st"] != "none"]
    if count_text(rows):
        lines += ["", f"النهارده: {count_text(rows)}"]
    if done:
        first = datetime.fromisoformat(min(a["at"] for a in log if a.get("kind") == "news" and a.get("day")))
        lines += [f"من {first.day}-{first.month} لحد النهارده: {len(done)} خبر", count_text(done, icons=True)]
    return "\n".join(lines)


def main():
    import leadlag as lm
    import news as nw
    t_now = now()
    state = _load(STATE, {})
    # أول تشغيلة: بنسجّل الأخبار الموجودة من غير ما نبعتها (عشان ميجيلكش سيل). NEWS_NO_SEED=true للتجربة بس.
    first_run = "seen" not in state and os.environ.get("NEWS_NO_SEED", "false").lower() != "true"
    seen = state.get("seen", {})
    cutoff = (t_now - timedelta(days=7)).timestamp()
    seen = {k: v for k, v in seen.items() if v >= cutoff}
    log = _load(LOG, [])
    sent = _load(SENT_LL, {})
    ll = lm.load()
    names = nw._load_names()

    all_t = tickers_all()
    prio = [t for t in priority_tickers() if t in all_t or t in names]
    batch = pick_batch(all_t, prio, state)
    print(f"[news_watch] {t_now:%Y-%m-%d %H:%M} | أسهم التشغيلة: {len(batch)} (مهمة {len(prio)}) | أزواج مرتبطة: "
          f"{len((ll or {}).get('pairs', []))} | سيناريوهات: {len((ll or {}).get('macro', []))}")

    market, per, notes = fetch(batch, names, t_now)
    fresh = lambda it: not first_run and it[2] * 24 <= MAX_AGE_H and key_of(it[0]) not in seen  # noqa: E731
    per_new = {t: [it for it in items if fresh(it)] for t, items in per.items()}
    per_new = {t: v for t, v in per_new.items() if v}
    mk_new = [it for it in market if fresh(it)]
    print(f"[news_watch] المصدر: {PROVIDER['name']} | عناوين السوق: {len(market)} (جديد {len(mk_new)}) | "
          f"أسهم ليها أخبار: {len(per)} (جديد {len(per_new)}): {', '.join(sorted(per))[:300]}")
    for items in list(per.values()) + [market]:
        for it in items:
            seen.setdefault(key_of(it[0]), t_now.timestamp())
    day_stats(state, t_now, len(mk_new) + sum(len(v) for v in per_new.values()))

    today = t_now.date().isoformat()
    GEMINI["off"] = state.get("gemini_off") == today     # الرصيد خلصان: منضيعش وقت كل تشغيلة النهاردة
    picked, how = assess_new(per_new, names)
    if GEMINI.get("billing"):
        state["gemini_off"] = today
    if GEMINI["last"]:
        k = "gemini_" + GEMINI["last"]
        state["day"][k] = state["day"].get(k, 0) + 1
    import egxdata
    snap = {}
    try:
        snap = egxdata.tv_snapshot()
    except Exception as e:  # noqa: BLE001
        print(f"[news_watch] TradingView: {str(e)[:120]}")

    sections = []
    stock_lines = []
    for t, rows in picked.items():
        for it, sent_, why, by in rows[:2]:
            d = 1 if sent_ == "إيجابي" else -1
            px = (snap.get(t) or {}).get("close")
            log.append({"kind": "news", "at": t_now.isoformat(), "t": t, "dir": d, "title": it[0][:160],
                        "px": px, "by": by, "res": None})
            followers = [p for p in lm.followers_of(ll, t)][:3]
            fl = ""
            if followers:
                fl = "\n   مرتبط بيه: " + "، ".join(
                    f"{p['follower']} ({'نفس الاتجاه' if p['dir'] == 'same' else 'عكسه'}، {p['hit_test']:.0f}%)" for p in followers)
            age = f"من {it[2] * 24:.0f} ساعة" if it[2] * 24 >= 1 else "من أقل من ساعة"
            stock_lines.append(f"{'🟢' if d > 0 else '🔴'} {t}: خبر {sent_} ({by}) → ممكن {'يطلع' if d > 0 else 'ينزل'}\n"
                               f"   «{it[0][:150]}» - {it[1] or 'مصدر غير معروف'}، {age}"
                               + (f"\n   {why}" if why else "") + fl)
    if stock_lines:
        sections.append("📰 أخبار أسهم جديدة:\n" + "\n".join(stock_lines[:MAX_ITEMS]))

    mlines = []
    seen_story = set()
    for it in mk_new:
        tags = macro_tags(it[0])
        if not tags:
            continue
        d = next((x for x, _ in tags if x), 0)
        leads = [lead for _, lead in tags if lead]
        if not d and not any(lm.followers_of(ll, lead) for lead in leads):
            continue                               # خبر عام من غير اتجاه ولا أسهم مرتبطة: مش هيفيدك
        k = key_of(it[0])[:25]
        if k in seen_story:
            continue
        seen_story.add(k)
        icon = "🟢" if d > 0 else ("🔴" if d < 0 else "🌍")
        line = f"{icon} «{it[0][:150]}» - {it[1] or ''}"
        if d:
            line += f"\n   أثره المتوقع على السوق: {'إيجابي' if d > 0 else 'سلبي'}"
        for lead in leads[:1]:
            fl = lm.followers_of(ll, lead)[:4]
            if fl:
                line += "\n   أسهم بتتأثر بيه تاريخيًا: " + "، ".join(
                    f"{p['follower']} ({'نفس الاتجاه' if p['dir'] == 'same' else 'عكسه'})" for p in fl)
        mlines.append(line)
    if mlines:
        sections.append("🏦 أخبار السوق والاقتصاد:\n" + "\n".join(mlines[:5]))

    # بعد القفل: تأكيد الأسهم المرتبطة لآخر جلسة
    llines = []
    if snap:
        dates = [v.get("date") for v in snap.values() if v.get("date")]
        sess = max(set(dates), key=dates.count) if dates else None
        after_close = not (t_now.weekday() in TRADING_DAYS and sess == t_now.date().isoformat()
                           and (t_now.hour, t_now.minute) < SESSION_END)
        if sess and after_close:
            llines = leadlag_lines(ll, snap, t_now, sent, log, sess)
    if llines:
        sections.append("🔗 أسهم مرتبطة (بعد القفل):\n" + "\n".join(llines[:12]))
    slines = scenario_lines(ll, macro_moves(), t_now, sent, log) if (ll or {}).get("macro") else []
    if slines:
        sections.append("\n".join(slines[:8]))

    bars = bars_with_today(egxdata.load_bars(), snap, t_now)
    log = settle_news(score_log(log), bars)[-600:]
    for k in sorted(sent):
        if k != "_macro" and k < (t_now - timedelta(days=12)).date().isoformat():
            sent.pop(k)

    if sections:
        foot = [accuracy_line(log, "news")]
        if llines or slines:
            foot.append(accuracy_line(log, "leadlag"))
        foot.append("⚠️ احتمالات من أخبار وإحصاء الماضي، مش ضمان ولا توصية بيع أو شرا.")
        send(f"🔔 تنبيه {t_now:%H:%M} ({AR_DAY[t_now.weekday()]})\n\n" + "\n\n".join(sections) + "\n\n" + "\n".join(foot))
    else:
        print("[news_watch] مفيش جديد يستاهل يتبعت")
    for n in notes:
        print("[news_watch]", n)
    hb = None if first_run else results_text(state, log, bars, snap, t_now)
    if hb:
        send(hb)
        state["hb_sent"] = t_now.date().isoformat()
    state.update(seen=seen, last_run=t_now.isoformat(), how=how)
    _save(STATE, state)
    _save(LOG, log)
    _save(SENT_LL, sent)


if __name__ == "__main__":
    main()
