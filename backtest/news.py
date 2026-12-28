"""
أخبار الأسهم: بيجيب آخر عناوين كل سهم (Google News، عربي وإنجليزي) وبيطلّع لكل سهم أثر الأخبار
(إيجابي / سلبي / محايد / مفيش، Gemini بيقرأ العناوين بس من غير معلومات من برا) + أهم عنوان ومصدره وعمره.

لو Gemini مش متاح (مفتاح ناقص أو فشل): التقييم بالكلمات المفتاحية.
"""

import json
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote
from xml.etree import ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NEWS_DIR = os.path.join(ROOT, "news")
NAMES_FILE = os.path.join(NEWS_DIR, "names.json")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
WINDOW_DAYS = 7
MAX_HEADLINES = 6
UA = {"User-Agent": "Mozilla/5.0 (compatible; egx-news-bot)"}
ICON = {"إيجابي": "🟢", "سلبي": "🔴", "محايد": "⚪", "مفيش": "▫️"}
BUY, SELL = "شراء", "بيع"
STATUS = {"gemini": "unused", "ar_names": 0}     # unused | ok | no_key | failed


# ============================================================
# أسماء الشركات (كاش في news/names.json)
# ============================================================
AR_FILE = os.path.join(os.path.dirname(NEWS_DIR), "data", "company_names_ar.json")


def clean_ar(name):
    """الاسم العربي من غير كلام الصفحات. «مباشر» ده اسم الموقع مش الشركة: كان متسجل لـ31 سهم
    فأي خبر من موقع مباشر (حتى السوق السعودي) كان بيتحسب عليهم كلهم."""
    a = re.sub(r"\(.*?\)|سعر سهم|ش\.?\s?م\.?\s?م\.?", " ", name or "")
    a = re.sub(r"\s+", " ", a).strip(" .-")
    a = re.sub(r"^(سهم|أسهم|شركة)\s+", "", a)
    return None if len(a) < 3 or a in ("مباشر", "معلومات مباشر") else a


def _load_names():
    def rd(f):
        try:
            with open(f, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}
    names, good = rd(NAMES_FILE), rd(AR_FILE)
    for t, rec in names.items():
        rec["ar"] = clean_ar(rec.get("ar")) or clean_ar(good.get(t))
    return names


def _save_names(d):
    os.makedirs(NEWS_DIR, exist_ok=True)
    with open(NAMES_FILE, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=1, sort_keys=True)


def _gemini(prompt):
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        STATUS["gemini"] = "no_key"
        raise RuntimeError("GEMINI_API_KEY مش متحدد")
    from google import genai
    client = genai.Client(api_key=key)
    resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return (resp.text or "").strip()


def _json_from(text):
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                return None
    return None


def _mubasher_ar(ticker):
    """الاسم العربي من صفحة Mubasher العربي (مصدر البوت نفسه): بنقرا <title> وناخد الجزء العربي قبل القوس."""
    try:
        import requests
        r = requests.get(f"https://www.mubasher.info/markets/EGX/stocks/{ticker}", headers=UA, timeout=15)
        r.raise_for_status()
        m = re.search(r"<title>(.*?)</title>", r.text, re.S)
        if not m:
            return None
        t = re.split(r"\s*[\(\|\-–—]\s*", m.group(1).strip())[0].strip()
        t = clean_ar(t) or ""
        if re.search(r"[\u0600-\u06FF]", t) and 2 <= len(t) <= 40:
            return t
    except Exception as e:  # noqa: BLE001
        print(f"[news] اسم عربي {ticker} (Mubasher): {str(e)[:80]}")
    return None


def resolve_names(tickers):
    """بيرجّع {ticker: {"en":..., "ar":...}}. الاسم الإنجليزي من Yahoo، والعربي من Gemini (للبحث بس)."""
    names = _load_names()
    need = [t for t in tickers if t not in names or not names[t].get("en")]
    if need:
        import yfinance as yf
        for t in need:
            en = None
            try:
                info = yf.Ticker(t + ".CA").info or {}
                en = info.get("longName") or info.get("shortName")
            except Exception as e:  # noqa: BLE001
                print(f"[news] اسم {t}: {str(e)[:80]}")
            names[t] = {"en": en, "ar": names.get(t, {}).get("ar")}
            time.sleep(0.3)
    for t in [t for t in tickers if not names.get(t, {}).get("ar")]:
        ar = _mubasher_ar(t)
        if ar:
            names.setdefault(t, {"en": None})["ar"] = ar
            need = need or [t]
        time.sleep(0.3)
    need_ar = [t for t in tickers if names.get(t, {}).get("en") and not names[t].get("ar")]
    if need_ar and os.environ.get("GEMINI_API_KEY"):
        try:
            lst = "\n".join(f"{t}: {names[t]['en']}" for t in need_ar)
            out = _json_from(_gemini(
                "دي شركات مقيدة في البورصة المصرية (الكود: الاسم بالإنجليزي). اكتب لكل شركة اسمها العربي الأشهر "
                "اللي بيتكتب بيه في الأخبار المصرية، من غير كلمة 'شركة' ولا 'ش.م.م'. لو مش متأكد اكتب null. "
                "رجّع JSON بس بالشكل {\"الكود\": \"الاسم\"}.\n" + lst))
            if isinstance(out, dict):
                for t in need_ar:
                    v = out.get(t)
                    if isinstance(v, str) and v.strip():
                        names[t]["ar"] = v.strip()
        except Exception as e:  # noqa: BLE001
            print(f"[news] أسماء عربي فشلت: {str(e)[:120]}")
    if need or need_ar:
        _save_names(names)
    return names


# ============================================================
# جلب العناوين
# ============================================================
def parse_rss(xml_text, now, window_days=WINDOW_DAYS):
    """بيرجّع [(title, source, age_days)] لعناوين آخر window_days يوم."""
    out = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        if not title:
            continue
        src = (it.findtext("source") or "").strip()
        if not src and " - " in title:
            title, src = title.rsplit(" - ", 1)
        try:
            dt = parsedate_to_datetime(it.findtext("pubDate") or "")
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            continue
        age = (now - dt).total_seconds() / 86400
        if -1 <= age <= window_days:
            out.append((title.strip(), src.strip(), max(age, 0.0)))
    return out


def _rss(query, lang, now):
    import requests
    if lang == "ar":
        loc = "hl=ar&gl=EG&ceid=EG:ar"
    else:
        loc = "hl=en-US&gl=EG&ceid=EG:en"
    url = f"https://news.google.com/rss/search?q={quote(query)}&{loc}"
    r = requests.get(url, headers=UA, timeout=15)
    r.raise_for_status()
    return parse_rss(r.text, now)


def _clean_en(en):
    return re.sub(r"\b(S\.?A\.?E\.?|Co\.?|Company|Ltd\.?|Egypt|Egyptian|For|Of|The)\b|[()&,]", " ", en or "", flags=re.I).split()


def relevant(title, ticker, nm):
    """العنوان لازم يذكر الشركة فعلاً (كود/اسم عربي/أول كلمتين من الاسم الإنجليزي) وإلا بنتجاهله.
    الاسم القصير (كلمة واحدة) لازم معاه إشارة لمصر أو البورصة."""
    tl = title.lower()
    if re.search(r"tradingview|simply wall st|stock analysis|\bestimates\b|marketscreener|investing\.com", tl):
        return False                                   # صفحات TradingView مش أخبار
    if re.search(r"مباراة|مباراه|(?<!\w)ودي(?:ة|ا|ًا)(?!\w)|الدوري|كرة القدم|كأس|بنتيجة|يهزم|يتعادل|يفوز على|يواجه|مواجهة|الأهلي|الزمالك|football|soccer|\bmatch\b|\bleague\b", tl):
        return False                                   # أخبار رياضة (أندية بتشارك اسم الشركة)
    if re.search(rf"(?<![A-Za-z]){re.escape(ticker.upper())}(?![A-Za-z])", title):   # الكود بحروف كبيرة بس (عشان "Middle East" متتحسبش EAST)
        return True
    ar = clean_ar(nm.get("ar"))
    if ar and re.search(rf"(?<!\w)[وبلف]?{re.escape(ar)}(?!\w)", title):
        if " " in ar or re.search(r"سهم|شركة|أرباح|خسائر|البورصة|«" + re.escape(ar) + "»", title):
            return True                                # الاسم الكلمة الواحدة (زي «فوري») لازم معاه إشارة لشركة
    w = _clean_en(nm.get("en"))
    if len(w) >= 2:
        return " ".join(w[:2]).lower() in tl
    if len(w) == 1:
        return bool(re.search(rf"\b{re.escape(w[0].lower())}\s+(company|co\b)", tl))
    return False


def fetch_headlines(ticker, nm, now):
    """عناوين السهم: بحث عربي بالاسم العربي + بحث إنجليزي بالاسم الإنجليزي (مدموجين بدون تكرار)."""
    qs = []
    if nm.get("ar"):
        qs.append((f"\"{nm['ar']}\" when:{WINDOW_DAYS}d", "ar"))
    if nm.get("en"):
        en = re.sub(r"\b(S\.?A\.?E\.?|Co\.?|Company|Ltd\.?|\(Egypt\)|Egypt)\b", "", nm["en"], flags=re.I).strip(" ,.-")
        qs.append((f"\"{en}\" Egypt when:{WINDOW_DAYS}d", "en"))
    if not qs:
        qs.append((f"{ticker} البورصة المصرية when:{WINDOW_DAYS}d", "ar"))
    seen, items = set(), []
    for q, lang in qs:
        try:
            for title, src, age in _rss(q, lang, now):
                if not relevant(title, ticker, nm):
                    continue
                k = re.sub(r"\W+", "", title.lower())[:60]
                if k not in seen:
                    seen.add(k)
                    items.append((title, src, age))
        except Exception as e:  # noqa: BLE001
            print(f"[news] {ticker} ({lang}): {str(e)[:100]}")
        time.sleep(0.4)
    items.sort(key=lambda x: x[2])
    return items[:MAX_HEADLINES]


# ============================================================
# تقييم الأثر (Gemini)
# ============================================================
def assess(batch, names):
    """batch: {ticker: [(title, source, age)]}. بيرجّع {ticker: (sentiment, why, idx_of_key_headline)}."""
    have = {t: h for t, h in batch.items() if h}
    if not have:
        return {}
    blocks = []
    for t, h in have.items():
        nm = names.get(t, {})
        blocks.append(f"### {t} ({nm.get('ar') or ''} / {nm.get('en') or ''})\n" +
                      "\n".join(f"{i}. {title} [{src}، من {age:.0f} يوم]" for i, (title, src, age) in enumerate(h)))
    prompt = (
        "انت محلل أخبار أسهم في البورصة المصرية. لكل سهم تحت عناوين أخبار آخر أسبوع. اعتمد على العناوين دي "
        "بس، من غير أي معلومة من برا ومن غير تخمين.\n"
        "حدد أثر الأخبار على سعر السهم الأيام الجاية: \"إيجابي\" (نتايج أحسن/توزيعات/صفقة/عقد/توسع/ترقية)، "
        "\"سلبي\" (خسائر/غرامة/قضية/تخفيض/أزمة/نقص مواد)، \"محايد\" (أخبار موجودة بس مش مؤثرة أو متضاربة)، "
        "أو \"مفيش\" لو مفيش عنوان عن الشركة نفسها (أخبار السوق العامة أو شركات تانية تتجاهلها).\n"
        "رجّع JSON بس بالشكل: {\"الكود\": {\"s\": \"إيجابي\", \"why\": \"جملة قصيرة بالمصري\", \"i\": رقم أهم عنوان}}\n\n"
        + "\n\n".join(blocks))
    out = _json_from(_gemini(prompt))
    STATUS["gemini"] = "ok" if out is not None else "failed"
    res = {}
    if isinstance(out, dict):
        for t in have:
            v = out.get(t)
            if isinstance(v, dict) and v.get("s") in ICON:
                try:
                    i = int(v.get("i", 0))
                except (TypeError, ValueError):
                    i = 0
                res[t] = (v["s"], str(v.get("why", "")).strip()[:140], i if 0 <= i < len(have[t]) else 0)
    return res



# ============================================================
# تقييم احتياطي بالكلمات المفتاحية (لو Gemini مش متاح): أبسط بكتير من الذكاء الاصطناعي
# ============================================================
POS = ["تقاوم", "تماسك", "ارتفاع أرباح", "ارتفاع الأرباح", "نمو الأرباح", "زيادة الأرباح", "ارتفاع صافي", "يحقق أرباح", "تحقق أرباح",
       "توزيع أرباح", "توزيعات", "أرباح نقدية", "صفقة", "عقد جديد", "تعاقد", "ترسية", "توسع", "استحواذ",
       "يتصدر ارتفاعات", "يرتفع", "ارتفاع", "صعود", "قفزة", "نمو", "رفع التوصية", "رفع القيمة", "موافقة",
       "profit rises", "profit jumps", "profit growth", "profit up", "dividend", "wins", "awarded", "contract",
       "acquisition", "acquires", "expansion", "surges", "jumps", "rises", "gains", "upgrade", "beats", "record high"]
NEG = ["خسائر", "خسارة", "تراجع الأرباح", "انخفاض الأرباح", "تراجع", "انخفاض", "هبوط", "ينخفض", "يتراجع", "يهبط",
       "غرامة", "قضية", "حجز", "إفلاس", "تعثر", "وقف النشاط", "توقف", "خفض التوصية", "تخفيض", "عقوبات", "شطب",
       "loss", "losses", "falls", "drops", "plunges", "slumps", "decline", "lawsuit", "fine", "penalty",
       "downgrade", "bankruptcy", "default", "probe", "investigation", "misses", "warning"]


def keyword_assess(batch):
    """{ticker: (sentiment, why, idx)} بالكلمات: مجموع (إيجابي - سلبي) على كل العناوين، والعنوان الأقوى هو المعروض."""
    res = {}
    for t, h in batch.items():
        if not h:
            continue
        tot, best, best_abs = 0, 0, -1
        for i, (title, _src, _age) in enumerate(h):
            tl = title.lower()
            sc = sum(1 for k in POS if k.lower() in tl) - sum(1 for k in NEG if k.lower() in tl)
            tot += sc
            if abs(sc) > best_abs:
                best, best_abs = i, abs(sc)
        sent = "إيجابي" if tot > 0 else ("سلبي" if tot < 0 else "محايد")
        res[t] = (sent, "", best)
    return res


def news_for(tickers, now=None):
    """الدالة الرئيسية: بترجّع {ticker: {"n", "sent", "why", "head": (title, src, age)}} أو {} لو فشل كل حاجة."""
    now = now or datetime.now(timezone.utc)
    tickers = list(dict.fromkeys(tickers))
    try:
        names = resolve_names(tickers)
        STATUS["ar_names"] = sum(1 for t in tickers if names.get(t, {}).get("ar"))
        print(f"[news] أسماء: {len(tickers)} سهم | عربي: {STATUS['ar_names']}")
        batch = {t: fetch_headlines(t, names.get(t, {}), now) for t in tickers}
    except Exception as e:  # noqa: BLE001
        print(f"[news] فشل الجلب: {e}")
        return {}
    used_kw = False
    try:
        verdict = assess(batch, names)
        if not verdict and any(batch.values()):
            raise RuntimeError("Gemini رجّع رد فاضي")
    except Exception as e:  # noqa: BLE001
        print(f"[news] تقييم Gemini فشل، هستخدم الكلمات المفتاحية: {str(e)[:150]}")
        if STATUS["gemini"] != "no_key":
            STATUS["gemini"] = "no_credit" if re.search(r"RESOURCE_EXHAUSTED|402|429|quota|credits", str(e), re.I) else "failed"
        verdict = keyword_assess(batch)
        used_kw = True
    out = {}
    for t in tickers:
        h = batch.get(t, [])
        v = verdict.get(t)
        info = {"n": len(h), "sent": v[0] if v else None, "why": v[1] if v else "", "kw": used_kw,
                "head": h[v[2]] if (v and h) else (h[0] if h else None)}
        if info["sent"] == "مفيش":
            info["head"] = None
        out[t] = info
    return out


def ensure_en_names(tickers, limit=300):
    """بيكمّل الأسماء الإنجليزي (من Yahoo) لأسهم القايمة اللي لسه ملهاش اسم، عشان البحث بالاسم في البوت.
    بيشتغل على دفعات (limit في كل تشغيل) ومبيعملش Mubasher ولا Gemini."""
    names = _load_names()
    need = [t for t in tickers if not names.get(t, {}).get("en")][:limit]
    if not need:
        return names
    import yfinance as yf
    got = 0
    for t in need:
        try:
            info = yf.Ticker(t + ".CA").info or {}
            en = info.get("longName") or info.get("shortName")
            if en:
                names.setdefault(t, {"ar": None})["en"] = en
                got += 1
        except Exception as e:  # noqa: BLE001
            print(f"[names] {t}: {str(e)[:60]}")
        time.sleep(0.25)
    if got:
        _save_names(names)
    print(f"[names] اتضاف {got} اسم إنجليزي من {len(need)} محاولة")
    return names
