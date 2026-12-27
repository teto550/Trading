"""
الحساب التجريبي بالفلوس: 100,000 جنيه، أسهم بعدد صحيح، عمولة في كل عملية.

القرارات نفسها (إمتى ندخل/نخرج) من swing_core.decide - نفس القواعد اللي اتختبرت. هنا بس التنفيذ بالجنيه:
  - المسا (signals_report): بيقرر أوامر بكره (شراء بمبلغ / بيع كل الكمية) وبيحفظها في orders.
  - الصبح أثناء الجلسة (movers_live → live_tick): بينفذ الأوامر بسعر الافتتاح الحقيقي، وبيراقب كل سهم في
    المحفظة كل دورتين ونص: لو السعر كسر الوقف المتحرك = انعكاس → بيبيع فورًا وبيبعت تنبيه 🚨.
  - لو التشغيل اللحظي ماشتغلش، المسا بينفذ اللي فاضل ببيانات اليوم (الافتتاح، وأقل سعر للوقف).

signals/account.json:
  cash, capital, fee, start, last_date
  pos:    {اسم: {shares, entry_px, entry_date, cost (المدفوع بالعمولة), peak_px, last_px, atr, days}}
  orders: [{side: buy|sell, name, why, decided, budget (للشراء), ref_px}]
  history:[{date, time, side, name, shares, price, amount, fee, pnl, pnl_pct, why}]
  equity: [[تاريخ, قيمة الحساب, مؤشر السوق]]
"""
import calendar
import json
import math
import os
from datetime import date, datetime
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FILE = os.environ.get("PAPER_ACCOUNT_FILE") or os.path.join(ROOT, "signals", "account.json")
CAPITAL = float(os.environ.get("PAPER_CAPITAL", "100000"))
TZ = ZoneInfo("Africa/Cairo")
LIMIT_GAP = 0.09
REASON_AR = {"cap": "خسر 12% من سعر الشراء", "stop": "ضرب الوقف المتحرك", "stop_live": "انعكاس لحظي: كسر الوقف المتحرك",
             "rank": "ترتيبه في الموديل نزل", "time": "خلص مدة الاحتفاظ", "regime": "السوق قلب لاتجاه هابط"}


def money(x):
    return f"{x:,.0f}"


def px(x):
    return f"{x:.3f}" if x < 1 else f"{x:.2f}"


def new(fee, start):
    return {"capital": CAPITAL, "cash": CAPITAL, "fee": fee, "start": start, "last_date": None,
            "pos": {}, "orders": [], "history": [], "equity": [], "alerts": {}}


class AccountCorrupt(RuntimeError):
    """ملف الحساب موجود بس بايظ ومقدرناش نرجّعه: منفتحش حساب جديد بداله (ده اللي مسح تاريخ الحساب في 16 ديسمبر)."""


MARKERS = ("<<<<<<< ", "=======", ">>>>>>> ")


def _resolve_markers(text):
    """لو git ساب علامات conflict في الملف (stash pop): بناخد الجزء الأحدث ("Stashed changes" = تعديلات التشغيل
    الحالي، أو "theirs" في rebase). بيرجّع النص المصلّح أو None."""
    if "<<<<<<< " not in text:
        return None
    out, side = [], None
    for line in text.splitlines(keepends=True):
        if line.startswith("<<<<<<< "):
            side = "ours"
            continue
        if side and line.rstrip("\n") == "=======":
            side = "theirs"
            continue
        if side and line.startswith(">>>>>>> "):
            side = None
            continue
        if side == "ours":
            continue
        out.append(line)
    return "".join(out)


def _git(*a):
    import subprocess
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=120)
    except Exception:  # noqa: BLE001
        return None


def _from_history():
    """آخر نسخة سليمة من الملف في تاريخ git (بنجيب تاريخ كفاية لو الـclone سطحي)."""
    rel = os.path.relpath(FILE, ROOT)
    ref = os.environ.get("GITHUB_REF_NAME", "main") or "main"
    _git("fetch", "-q", "--depth=80", "origin", ref)
    for rev in ("HEAD", "FETCH_HEAD"):
        r = _git("log", "--format=%H", "-n", "80", rev, "--", rel)
        if not r or r.returncode != 0:
            continue
        for h in r.stdout.split():
            sh = _git("show", f"{h}:{rel}")
            if not sh or sh.returncode != 0:
                continue
            try:
                acc = json.loads(sh.stdout)
            except ValueError:
                continue
            if isinstance(acc, dict) and "cash" in acc:
                print(f"[الحساب التجريبي] رجّعت آخر نسخة سليمة من commit {h[:7]}")
                return acc
    return None


def _valid(acc):
    return isinstance(acc, dict) and all(k in acc for k in ("cash", "pos", "orders", "history", "equity"))


def load():
    """بيرجّع الحساب، أو None لو الملف مش موجود أصلًا (أول مرة). لو الملف بايظ: بيحاول يصلحه (علامات conflict)
    أو يرجّع آخر نسخة سليمة من git ويحفظها. لو فشل كل ده بيرفع AccountCorrupt بدل ما يفتح حساب جديد."""
    try:
        with open(FILE, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    try:
        acc = json.loads(text)
        if _valid(acc):
            return acc
    except ValueError:
        pass
    print(f"[الحساب التجريبي] ⚠️ الملف {FILE} بايظ، بحاول أصلحه", flush=True)
    fixed = _resolve_markers(text)
    acc = None
    if fixed is not None:
        try:
            acc = json.loads(fixed)
            print("[الحساب التجريبي] اتصلح من علامات الـconflict (أخدت أحدث نسخة)")
        except ValueError:
            acc = None
    if not _valid(acc):
        acc = _from_history()
    if not _valid(acc):
        raise AccountCorrupt(f"ملف الحساب {FILE} بايظ ومفيش نسخة سليمة في git")
    save(acc)
    return acc


def save(acc):
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    acc["history"] = acc["history"][-1000:]
    acc["equity"] = acc["equity"][-2000:]
    tmp = FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(acc, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, FILE)          # كتابة ذرية: ملف نص مكتوب مايتحفظش أبدًا


def git_sync(msg="paper account [skip ci]"):
    """على GitHub Actions: push لملف الحساب فورًا (عشان أي تنفيذ لحظي ميضيعش لو الـjob وقع، و"محفظتي" تشوفه).
    بيشتغل في worktree منفصل فوق آخر نسخة على GitHub، فمبيلمسش ملفات الـjob الشغالة ومفيش stash/conflict
    (الطريقة القديمة pull --autostash سابت علامات conflict جوه account.json واتعملها commit)."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    import random
    import shutil
    import tempfile
    import time as _t
    rel = os.path.relpath(FILE, ROOT)
    ref = os.environ.get("GITHUB_REF_NAME", "main") or "main"
    with open(FILE, encoding="utf-8") as fh:
        json.load(fh)                 # منبعتش ملف بايظ أبدًا
    for _ in range(5):
        wt = tempfile.mkdtemp(prefix="acct_")
        try:
            f = _git("fetch", "-q", "--depth=1", "origin", ref)
            if not f or f.returncode != 0:
                raise RuntimeError("fetch")
            a = _git("worktree", "add", "-q", "--detach", wt, "FETCH_HEAD")
            if not a or a.returncode != 0:
                raise RuntimeError("worktree")
            dst = os.path.join(wt, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(FILE, dst)
            _git("-C", wt, "add", rel)
            if _git("-C", wt, "diff", "--cached", "--quiet").returncode == 0:
                return
            _git("-C", wt, "-c", "user.name=alert-bot", "-c", "user.email=bot@users.noreply.github.com",
                 "commit", "-q", "-m", msg)
            p = _git("-C", wt, "push", "-q", "origin", f"HEAD:{ref}")
            if p and p.returncode == 0:
                return
        except Exception as e:  # noqa: BLE001
            print("[الحساب التجريبي] git_sync:", e)
        finally:
            _git("worktree", "remove", "--force", wt)
            shutil.rmtree(wt, ignore_errors=True)
        _t.sleep(3 + random.random() * 5)
    print("[الحساب التجريبي] push فشل، هيتعمل في آخر الـjob")


def stop_px(ps, k):
    return ps["peak_px"] * (1 - k * ps["atr"]) if k else None


def equity(acc, prices=None):
    prices = prices or {}
    return acc["cash"] + sum(ps["shares"] * prices.get(n, ps["last_px"]) for n, ps in acc["pos"].items())


# ============================================================
# التنفيذ
# ============================================================
def buy(acc, name, price, budget, when, why="signal", atr=0.03):
    """بيشتري أكبر عدد أسهم صحيح في حدود budget (والكاش). بيرجّع سجل العملية أو None."""
    fee = acc["fee"]
    budget = min(budget, acc["cash"])
    shares = int(math.floor(budget / (price * (1 + fee))))
    if shares <= 0 or name in acc["pos"]:
        return None
    amount = shares * price
    f = amount * fee
    acc["cash"] -= amount + f
    acc["pos"][name] = {"shares": shares, "entry_px": price, "entry_date": when[0], "cost": amount + f,
                        "peak_px": price, "last_px": price, "atr": float(atr), "days": 0, "last_date": ""}
    rec = {"date": when[0], "time": when[1], "side": "buy", "name": name, "shares": shares, "price": price,
           "amount": round(amount, 2), "fee": round(f, 2), "why": why}
    acc["history"].append(rec)
    return rec


def sell(acc, name, price, when, why):
    ps = acc["pos"].pop(name, None)
    if not ps:
        return None
    amount = ps["shares"] * price
    f = amount * acc["fee"]
    acc["cash"] += amount - f
    pnl = amount - f - ps["cost"]
    rec = {"date": when[0], "time": when[1], "side": "sell", "name": name, "shares": ps["shares"], "price": price,
           "amount": round(amount, 2), "fee": round(f, 2), "pnl": round(pnl, 2),
           "pnl_pct": round(pnl / ps["cost"] * 100, 2), "why": why, "entry_date": ps["entry_date"],
           "entry_px": ps["entry_px"], "days": ps["days"]}
    acc["history"].append(rec)
    return rec


def adjust_actions(acc, prevs, day, prev_day):
    """أسهم مجانية / تجزئة: TradingView بيعدّل قفلة امبارح (prev) بعد التوزيع، فلو prev بعيد عن آخر سعر عندنا
    بأكتر من 5% يبقى فيه إجراء على السهم → نضرب عدد الأسهم في المعامل ونقسم الأسعار عليه (القيمة متتغيرش).
    من غير ده، سهم وزّع مجاني 20% كان هيبان كأنه وقع 20% ويتباع غلط. بيرجّع قايمة رسايل."""
    out = []
    for n, ps in acc["pos"].items():
        pv = prevs.get(n)
        # بنقارن بس لو آخر سعر عندنا هو قفلة الجلسة اللي قبلها بالظبط (وإلا الفرق ممكن يكون حركة حقيقية)
        if (not pv or pv <= 0 or ps.get("adj_day") == day or ps.get("entry_date") == day
                or not prev_day or ps.get("last_date") != prev_day):
            continue
        f = ps["last_px"] / pv
        if 0.95 <= f <= 1.05 or not (0.2 <= f <= 10):
            continue
        old = ps["shares"]
        ps["shares"] = int(round(old * f))
        for k in ("entry_px", "peak_px", "last_px"):
            ps[k] = ps[k] / f
        ps["adj_day"] = day
        acc["history"].append({"date": day, "time": "", "side": "action", "name": n, "shares": ps["shares"],
                               "price": ps["last_px"], "amount": 0, "fee": 0, "why": f"تعديل {f:.4f}"})
        out.append(f"ℹ️ {n}: إجراء على السهم (أسهم مجانية/تجزئة بمعامل {f:.3f}) → الأسهم بقت {ps['shares']:,} بدل {old:,}، "
                   f"وسعر الشراء المعدّل {px(ps['entry_px'])}. قيمة المركز متغيرتش.")
    return out


def fill_orders(acc, opens, prevs, when):
    """تنفيذ أوامر الافتتاح: البيع الأول (عشان الكاش) وبعدين الشراء. opens/prevs: {اسم: سعر}.
    الأوامر اللي سعرها مش متاح بتفضل مستنية. بيرجّع قايمة العمليات."""
    done, left = [], []
    for o in sorted(acc["orders"], key=lambda o: o["side"] != "sell"):
        op = opens.get(o["name"])
        if not op or op <= 0:
            left.append(o)
            continue
        if o["side"] == "sell":
            ps0 = acc["pos"].get(o["name"], {})
            slip = o.get("slip", ps0.get("slip", 0.0))
            r = sell(acc, o["name"], round(op * (1 - slip), 4), when, o["why"])
        else:
            pv = prevs.get(o["name"])
            if pv and op >= pv * (1 + LIMIT_GAP):
                done.append({"side": "skip", "name": o["name"], "price": op,
                             "why": "فتح على الحد الأعلى، مش هنطارده"})
                continue
            slip = o.get("slip", 0.0)       # نص فرق سعر الشراء/البيع المقدّر: بنشتري أغلى شوية من الافتتاح زي الحقيقة
            r = buy(acc, o["name"], round(op * (1 + slip), 4), o["budget"], when, o.get("why", "signal"), o.get("atr", 0.03))
            if r:
                acc["pos"][o["name"]]["slip"] = slip
            if r is None:
                done.append({"side": "skip", "name": o["name"], "price": op, "why": "الكاش مش كفاية"})
                continue
        if r:
            done.append(r)
    acc["orders"] = left
    return done


def trade_line(r, day=None):
    pre = f"[{r['date']}] " if day and r.get("date") and r["date"] != day else ""
    return pre + _trade_line(r)


def _nm(t):
    """«اسم الشركة (الكود)»"""
    try:
        nm = company_name(t)
    except Exception:  # noqa: BLE001
        nm = t
    return t if not t or nm == t else f"{nm} ({t})"


def _trade_line(r):
    if r["side"] == "note":
        return r["why"]
    if r["side"] == "buy":
        return (f"🛒 اشتريت {r['shares']:,} سهم {_nm(r['name'])} بسعر {px(r['price'])} = {money(r['amount'])} جنيه "
                f"(+ عمولة {money(r['fee'])})")
    if r["side"] == "sell":
        icon = "💰" if r["pnl"] > 0 else "🔻"
        return (f"{icon} بعت {r['shares']:,} سهم {_nm(r['name'])} بسعر {px(r['price'])} = {money(r['amount'])} جنيه | "
                f"{'مكسب' if r['pnl'] > 0 else 'خسارة'} {money(abs(r['pnl']))} جنيه ({r['pnl_pct']:+.1f}%) "
                f"بعد {r.get('days', 0)} جلسة | السبب: {REASON_AR.get(r['why'], r['why'])}")
    return f"⏭ {_nm(r['name'])}: اتلغى الأمر ({r['why']})"


def summary_lines(acc, prices=None, mkt_ret=None):
    eq = equity(acc, prices)
    inv = eq - acc["cash"]
    pnl = eq - acc["capital"]
    closed = [h for h in acc["history"] if h["side"] == "sell"]
    wins = [h for h in closed if h["pnl"] > 0]
    L = [f"💼 الحساب التجريبي (بدأ {acc['start']} بـ {money(acc['capital'])} جنيه):",
         f"   القيمة دلوقتي {money(eq)} جنيه ({pnl / acc['capital'] * 100:+.2f}%) | كاش {money(acc['cash'])} | "
         f"في الأسهم {money(inv)}" + (f" | متوسط كل الأسهم في نفس الفترة {mkt_ret:+.2f}%" if mkt_ret is not None else "")]
    if closed:
        tot = sum(h["pnl"] for h in closed)
        L.append(f"   صفقات مقفولة {len(closed)}: كسبانة {len(wins)} | صافي المقفول {'+' if tot >= 0 else '-'}{money(abs(tot))} جنيه")
    return L


_NAMES = {}


def company_name(t):
    """اسم الشركة زي ما بيتكتب عادي: من data/company_names_ar.json، وإلا الاسم العربي من news/names.json لو سليم،
    وإلا الإنجليزي من غير S.A.E وكلام الشركات، وإلا الكود نفسه."""
    import re
    if not _NAMES:
        for f in ("data/company_names_ar.json", "news/names.json"):
            try:
                with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
                    _NAMES[f] = json.load(fh)
            except (OSError, ValueError):
                _NAMES[f] = {}
    ar = _NAMES["data/company_names_ar.json"].get(t)
    if ar and not t.startswith("_"):
        return ar
    rec = _NAMES["news/names.json"].get(t) or {}
    a = (rec.get("ar") or "").replace("سعر سهم", "").replace("شركة ", "").replace("ش م م", "").strip()
    if len(a) >= 5 and a != "مباشر":
        return a
    en = rec.get("en") or ""
    en = re.sub(r"\(?S\.?\s?A\.?\s?E\.?\)?|\bSAE\b|\bJ\.S\.C\b|Company|\bCo\b\.?", "", en, flags=re.I)
    en = re.sub(r"\s{2,}", " ", en).strip(" -,.()")
    return en or t


def _bar(pct):
    """مربعات ملونة على قد النسبة (مربع لكل 2%، أقصى 5) عشان المكسب/الخسارة يبان من أول نظرة."""
    n = min(5, max(1, int(abs(pct) // 2) + 1)) if abs(pct) >= 0.05 else 0
    return ("🟩" if pct > 0 else "🟥") * n if n else "⬜"


_AR_DAY = ["الاتنين", "التلات", "الأربع", "الخميس", "الجمعة", "السبت", "الأحد"]
_AR_MONTH = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def _count(n, one, two, few, many):
    """العدد بالعربي: يوم، يومين، 3 أيام، 28 يوم."""
    return one if n == 1 else two if n == 2 else f"{n} {few}" if 3 <= n <= 10 else f"{n} {many}"


def held_text(d0, d1):
    """المدة بين تاريخين بكلام سهل: "28 يوم"، "شهر و5 أيام"، "سنة وشهرين"."""
    n = (d1 - d0).days
    if n <= 0:
        return "النهاردة"
    m = (d1.year - d0.year) * 12 + d1.month - d0.month - (d1.day < d0.day)
    if m < 1:
        return _count(n, "يوم واحد", "يومين", "أيام", "يوم")
    y, mm = divmod(m, 12)
    yy, m0 = divmod(d0.year * 12 + d0.month - 1 + m, 12)       # آخر "عيد شهري" للشراء، والباقي أيام
    last = date(yy, m0 + 1, min(d0.day, calendar.monthrange(yy, m0 + 1)[1]))
    parts = [_count(y, "سنة", "سنتين", "سنين", "سنة")] if y else []
    if mm:
        parts.append(_count(mm, "شهر", "شهرين", "شهور", "شهر"))
    if (d1 - last).days and not y:
        parts.append(_count((d1 - last).days, "يوم", "يومين", "أيام", "يوم"))
    return " و".join(parts)


def bought_line(ps, today=None):
    """سطر تاريخ الشراء والمدة، أو None لو التاريخ مش متسجل."""
    try:
        d0 = date.fromisoformat(str(ps.get("entry_date"))[:10])
    except ValueError:
        return None
    today = today or datetime.now(TZ).date()
    day = f"{_AR_DAY[d0.weekday()]} {d0.day} {_AR_MONTH[d0.month - 1]} {d0.year}"
    held = held_text(d0, today)
    if held == "النهاردة":
        return f"   📅 اشتريناه النهاردة ({day})"
    s = int(ps.get("days") or 0)
    return (f"   📅 اشتريناه يوم {day}\n   ⏳ عدّى عليه {held}"
            + (f" ({_count(s, 'جلسة واحدة', 'جلستين', 'جلسات', 'جلسة')} تداول)" if s else ""))


def market_line(name, ret, ours):
    """سطر مقارنة المحفظة بمؤشر. ret=None يعني الرقم مش متاح، وبنقول كده بدل ما نخفي المقارنة."""
    if ret is None:
        return f"   ⚪ {name}: مش متاح دلوقتي"
    return (f"   {'📈' if ret >= 0 else '📉'} {name} في نفس الفترة {ret:+.1f}% "
            + ("(إحنا أحسن)" if ours > ret else "(هو أحسن مننا)"))


def holding_lines(acc, prices=None, stop_k=None, mkt_ret=None, today=None, idx_ret=None):
    """المحفظة سهم سهم بشكل واضح: اسم الشركة، اشترينا بكام، السعر دلوقتي، المكسب/الخسارة بالجنيه وبالنسبة، وتاريخ الشراء والمدة.
    بيرجّع list سطور، الأحسن الأول، وفي الآخر إجمالي الأسهم."""
    prices = prices or {}
    rows = []
    for n, ps in acc["pos"].items():
        p = float(prices.get(n) or ps["last_px"])
        val = ps["shares"] * p
        pnl = val - ps["cost"]
        pct = pnl / ps["cost"] * 100 if ps["cost"] else 0.0
        rows.append((pct, n, ps, p, pnl))
    rows.sort(key=lambda r: -r[0])
    k = len(rows)
    cnt = "سهم واحد" if k == 1 else ("سهمين" if k == 2 else (f"{k} أسهم" if 3 <= k <= 10 else f"{k} سهم"))
    L = [f"📂 المحفظة ({cnt}):"]
    for pct, n, ps, p, pnl in rows:
        up = pnl >= 0
        L += ["",
              f"{'🟢' if up else '🔴'} {company_name(n)} ({n})",
              f"   اشترينا بـ {px(ps['entry_px'])} ← دلوقتي {px(p)} جنيه  ({ps['shares']:,} سهم)",
              f"   {'✅ مكسب' if up else '🔻 خسارة'} {'+' if up else '-'}{money(abs(pnl))} جنيه | {pct:+.1f}%  {_bar(pct)}"]
        b = bought_line(ps, today)
        if b:
            L.append(b)
        st = stop_px(ps, stop_k) if stop_k else None
        if st:
            L.append(f"   🛑 هيبيع لو نزل تحت {px(st)}")
    cost = sum(r[2]["cost"] for r in rows)
    val = sum(r[2]["shares"] * r[3] for r in rows)
    tot = val - cost
    eq = acc["cash"] + val
    cap = acc.get("capital") or eq
    all_pnl = eq - cap
    win = sum(1 for r in rows if r[4] >= 0)

    def res(x, base):
        pct = x / base * 100 if base else 0.0
        return (f"   {'✅ مكسب +' if x >= 0 else '🔻 خسارة -'}{money(abs(x))} جنيه | {pct:+.1f}%  {_bar(pct)}")

    L += ["", "━━━━━━━━━━━━", "📊 الإجمالي:"]
    if rows:
        L += [f"{'🟢' if tot >= 0 else '🔴'} الفلوس اللي في الأسهم: دفعنا {money(cost)} ← قيمتها دلوقتي {money(val)} جنيه",
              res(tot, cost),
              f"   كسبانين {win} وخسرانين {len(rows) - win}"]
    L += ["",
          f"{'🟢' if all_pnl >= 0 else '🔴'} المحفظة كلها (أسهم + كاش {money(acc['cash'])}): "
          f"بدأت بـ {money(cap)} ← دلوقتي {money(eq)} جنيه",
          res(all_pnl, cap)]
    done_pnl = all_pnl - tot                     # اللي اتحقق فعلًا من صفقات اتباعت (بالعمولات)
    if rows and abs(done_pnl) >= 1:
        L.append(f"   منها صفقات اتقفلت قبل كده: {'مكسب +' if done_pnl >= 0 else 'خسارة -'}{money(abs(done_pnl))} جنيه")
    L.append(market_line("مؤشر EGX30", idx_ret, all_pnl / cap * 100))
    if mkt_ret is not None:
        L.append(market_line("متوسط كل الأسهم", mkt_ret, all_pnl / cap * 100))
    return L


# ============================================================
# المراقبة اللحظية (بتتنادى من movers_live كل دورة)
# ============================================================
def live_params():
    """(معامل الوقف, عمق البيع اللحظي أو None) من إعدادات الباكتست. None = تنبيه لحظي بس والبيع بيستنى القفلة
    (الباكتست لقى إن البيع أول ما السعر يلمس الوقف أسوأ: الأسهم بتلمسه وترجع)."""
    try:
        live = os.path.join(HERE, "results", "swing_live.json")
        with open(live if os.path.exists(live) else os.path.join(HERE, "results", "swing_best.json"), encoding="utf-8") as fh:
            m = json.load(fh)
        k = float(m["params"].get("trail_k") or 0) or None
        extra = m.get("live_extra")
        ov = os.path.join(HERE, "results", "swing_override.json")
        if os.path.exists(ov):
            with open(ov, encoding="utf-8") as fh:
                k = float(json.load(fh).get("trail_k", k or 0)) or k
    except (OSError, ValueError, KeyError):
        k, extra = 2.5, None
    if os.environ.get("PAPER_INTRADAY_STOP", "true").lower() != "true":
        extra = None
    return k, extra


def live_tick(snap, now, kp, send, today=None):
    """snap: لقطة TradingView {اسم: {open, close, high, prev, date}}. بينفذ أوامر الافتتاح، وبيبيع فورًا لو
    سهم في المحفظة كسر الوقف المتحرك (انعكاس)، وبيحذّر مرة لو بينعكس بقوة وقرب من الوقف. بيرجّع True لو اتغير حاجة."""
    acc = load()
    if not acc:
        return False
    k, extra = kp if isinstance(kp, tuple) else (kp, None)
    today = today or now.strftime("%Y-%m-%d")
    when = (today, now.strftime("%H:%M"))
    changed = False
    live = {n: r for n, r in snap.items() if r.get("date") == today}
    if not live:
        return False
    # 0) أسهم مجانية/تجزئة قبل أي مقارنة بالوقف
    try:
        import egxdata
        prev_day = max([d for d in egxdata.load_bars() if d < today] or [None])
    except Exception:  # noqa: BLE001
        prev_day = None
    adj = adjust_actions(acc, {n: r.get("prev") for n, r in live.items()}, today, prev_day)
    if adj:
        changed = True
        send("\n".join(adj))
    # 0.5) ترشيحات البوت (🔮) وأوامر الشراء: لو سهم منهم قلب جامد أثناء الجلسة → تنبيه مرة واحدة
    try:
        with open(os.path.join(ROOT, "forecast", "swing.json"), encoding="utf-8") as fh:
            fc = json.load(fh)
    except (OSError, ValueError):
        fc = {}
    watch = list(dict.fromkeys(fc.get("picks", []) + [o["name"] for o in acc["orders"] if o["side"] == "buy"]))
    al = acc.setdefault("alerts", {})
    if al.get("date") != today:
        acc["alerts"] = al = {"date": today, "warned": []}
    turned = al.setdefault("turned", [])
    for n in watch:
        r = live.get(n)
        info = fc.get("stocks", {}).get(n, {})
        if not r or n in acc["pos"] or n in turned or not r.get("prev"):
            continue
        atr = (info.get("atr") or 3.0) / 100
        p, pv, hi = r["close"], r["prev"], r.get("high") or r["close"]
        day_chg, from_hi = p / pv - 1, p / hi - 1
        sma = info.get("sma50_px")
        if day_chg <= -max(0.04, 2 * atr) or from_hi <= -max(0.05, 2.5 * atr) or (sma and pv >= sma > p):
            turned.append(n)
            changed = True
            why = []
            if day_chg <= -max(0.04, 2 * atr):
                why.append(f"نازل {day_chg * 100:+.1f}% النهاردة (تقريبًا {abs(day_chg) / atr:.1f}× حركته العادية)")
            if from_hi <= -max(0.05, 2.5 * atr):
                why.append(f"نزل {abs(from_hi) * 100:.1f}% من أعلى سعر النهاردة {px(hi)}")
            if sma and pv >= sma > p:
                why.append(f"كسر متوسط 50 جلسة ({px(sma)}) - ده شرط من شروط الشراء")
            ordered = any(o["name"] == n and o["side"] == "buy" for o in acc["orders"])
            send(f"🔄 البوت غيّر رأيه في {n} ({now:%H:%M}): السهم بيتحرك عكس التوقع\n• " + "\n• ".join(why)
                 + f"\nالسعر دلوقتي {px(p)}. "
                 + ("فلغيت أمر الشراء بتاعه (مش هشتريه النهاردة)." if ordered else
                    "لو قفل تحت متوسط 50 جلسة هيطلع من الترشيحات ومش هيشتريه."))
            if ordered:
                acc["orders"] = [o for o in acc["orders"] if not (o["name"] == n and o["side"] == "buy")]
                acc["history"].append({"date": today, "time": when[1], "side": "cancel", "name": n, "shares": 0,
                                       "price": p, "amount": 0, "fee": 0, "why": "اتلغى: السهم قلب قبل التنفيذ"})
    # 1) أوامر الافتتاح
    if acc["orders"] and (now.hour, now.minute) >= (10, 2):
        opens = {n: (r.get("open") or None) for n, r in live.items()}
        prevs = {n: r.get("prev") for n, r in live.items()}
        done = fill_orders(acc, opens, prevs, when)
        if done:
            changed = True
            send("🧾 تنفيذ أوامر الافتتاح - " + f"{now:%H:%M}\n\n" + "\n".join(trade_line(r) for r in done)
                 + "\n\n" + "\n".join(summary_lines(acc, {n: r["close"] for n, r in live.items()})))
    # 2) الانعكاس: كسر الوقف أثناء الجلسة
    al = acc.setdefault("alerts", {})
    if al.get("date") != today:
        acc["alerts"] = al = {"date": today, "warned": []}
    sold = []
    for n in list(acc["pos"]):
        r = live.get(n)
        if not r:
            continue
        ps = acc["pos"][n]
        p = r["close"]
        stop = stop_px(ps, k)
        deep = stop_px(ps, k + extra) if (k and extra is not None) else None
        if deep and p <= deep:
            rec = sell(acc, n, round(p * (1 - ps.get("slip", 0.0)), 4), when, "stop_live")
            if rec:
                sold.append((rec, deep, r))
            continue
        broke = al.setdefault("broke", [])
        if stop and p <= stop and n not in broke:
            broke.append(n)
            changed = True
            send(f"🚨 انعكاس شديد في {n}: السعر {px(p)} كسر الوقف المتحرك {px(stop)} "
                 f"(النهاردة {((p / r['prev']) - 1) * 100 if r.get('prev') else 0:+.1f}%، أعلى سعر {px(r.get('high') or p)})\n"
                 f"المركز: {ps['shares']:,} سهم من {px(ps['entry_px'])} = {money(ps['shares'] * p)} جنيه "
                 f"({(p / ps['entry_px'] - 1) * 100:+.1f}%)\n"
                 + ("لو قفل تحت الوقف هبيعه عند افتتاح بكره (القاعدة المتختبرة)"
                    + (f"، ولو نزل لـ{px(deep)} هبيع فورًا." if deep else
                       ". الباكتست بيقول البيع أول ما يلمس الوقف أسوأ من استنى القفلة (أسهم كتير بتلمسه وترجع)، "
                       "بس لو عايز تخرج بإيدك دلوقتي ده وقته.")))
            continue
        hi = r.get("high") or p
        drop_hi = (p / hi - 1) if hi else 0
        if (stop and n not in al["warned"] and n not in broke and drop_hi <= -1.5 * ps["atr"] and p <= stop * (1 + ps["atr"])):
            al["warned"].append(n)
            changed = True
            send(f"⚠️ انعكاس بيتكوّن في {n}: نزل {abs(drop_hi) * 100:.1f}% من أعلى سعر النهاردة ({px(hi)}) ووصل {px(p)}\n"
                 f"الوقف المتحرك {px(stop)} (فاضل {(p / stop - 1) * 100:.1f}%). لو كسره هبيع على طول.\n"
                 f"المركز: {ps['shares']:,} سهم من {px(ps['entry_px'])} ({(p / ps['entry_px'] - 1) * 100:+.1f}%)")
    if sold:
        changed = True
        L = [f"🚨 انهيار - بيع فوري {now:%H:%M}", ""]
        for rec, stop, r in sold:
            L.append(trade_line(rec))
            L.append(f"   السعر نزل تحت مستوى الانهيار {px(stop)} (النهاردة {((r['close'] / r['prev']) - 1) * 100 if r.get('prev') else 0:+.1f}%، "
                     f"وأعلى سعر كان {px(r.get('high') or r['close'])}). الخروج بدري بيحمي من نزول أكتر.")
        L += ["", *summary_lines(acc, {n: r["close"] for n, r in live.items()}),
              "", "⚠️ تجريبي: نفس القاعدة اللي في الباكتست (الوقف المتحرك)، بس بتتنفذ لحظيًا. مش ضمان إنه هيكمل نزول."]
        send("\n".join(L))
    if changed:
        save(acc)
        git_sync()
    return changed
