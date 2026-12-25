"""
حساب ظل: نفس الحساب الوهمي بالظبط + قاعدة واحدة زيادة (بيع أي سهم يقفل خسران 12% من سعر الشراء).
بيبدأ نسخة من الحساب الأساسي (نفس الكاش والأسهم)، وبعدها كل واحد بيمشي بقواعده. مبيلمسش الحساب الأساسي.

شروط الترقية مكتوبة ومقفولة من 25/12/2026، ومفيش ترقية أوتوماتيك - القرار لديفيد:
  1) 12 شهر على الأقل و30 صفقة مقفولة في حساب الظل.
  2) عائد أعلى من الأساسي بعد كل التكاليف.
  3) أقصى هبوط مش أسوأ.
  4) Sharpe أعلى بـ0.10 على الأقل.
  5) لو شلنا أكتر سهم نفع حساب الظل، يفضل كسبان الفرق.
"""
import copy
import os

import numpy as np
import pandas as pd

import paper_account as pa

LOSS_CAP = 0.12
MIN_DAYS, MIN_TRADES, MIN_SHARPE = 365, 30, 0.10


def path():
    return os.path.join(os.path.dirname(pa.FILE), "shadow12.json")


def _stats(eq):
    x = np.array([e[1] for e in eq], float)
    if len(x) < 2:
        return 0.0, 0.0, 0.0
    r = np.diff(x) / x[:-1]
    sh = r.mean() / r.std() * 245 ** .5 if len(r) > 20 and r.std() > 0 else 0.0
    return (x[-1] / x[0] - 1) * 100, (x / np.maximum.accumulate(x) - 1).min() * 100, sh


def _by_name(acc, start):
    out = {}
    for h in acc["history"]:
        if h["side"] == "sell" and h["date"] > start:
            out[h["name"]] = out.get(h["name"], 0.0) + h["pnl"]
    for n, ps in acc["pos"].items():
        out[n] = out.get(n, 0.0) + ps["shares"] * ps["last_px"] - ps["cost"]
    return out


def compare(main, sh):
    s = sh["shadow_start"]
    a, b = ([e for e in x["equity"] if e[0] >= s] for x in (main, sh))
    (ra, da, sa), (rb, db, sb) = _stats(a), _stats(b)
    days = (pd.Timestamp(b[-1][0]) - pd.Timestamp(s)).days if b else 0
    n = sum(1 for h in sh["history"] if h["side"] == "sell" and h["date"] > s)
    pa_, pb = _by_name(main, s), _by_name(sh, s)
    d = {k: pb.get(k, 0.0) - pa_.get(k, 0.0) for k in set(pa_) | set(pb)}
    rest = sum(d.values()) - max(d.values(), default=0.0)
    checks = {"12 شهر و30 صفقة": days >= MIN_DAYS and n >= MIN_TRADES, "عائد أعلى": rb > ra, "هبوط مش أسوأ": db >= da,
              "Sharpe أعلى بـ0.10": sb >= sa + MIN_SHARPE, "مش بسبب سهم واحد": rest > 0}
    return dict(start=s, days=days, trades=n, main=(ra, da, sa), shadow=(rb, db, sb), checks=checks, ok=all(checks.values()))


def lines(c):
    if not c["checks"]["12 شهر و30 صفقة"]:
        end = f"لسه بدري على الحكم: عدّى {c['days']} يوم من {MIN_DAYS}، واتقفل {c['trades']} صفقة من {MIN_TRADES}."
    elif c["ok"]:
        end = "✅ كل الشروط اتحققت. القرار ليك: نعتمد القاعدة ولا لأ."
    else:
        end = "❌ الشروط متحققتش: " + "، ".join(k for k, v in c["checks"].items() if not v) + "."
    return ["🧪 تجربة بيع أي سهم يخسر 12% (من " + c["start"] + "):",
            f"   الأساسي {c['main'][0]:+.2f}% (أقصى هبوط {c['main'][1]:.1f}%) | التجربة {c['shadow'][0]:+.2f}% (أقصى هبوط {c['shadow'][1]:.1f}%)",
            "   " + end]


def update(run_account, D, p, bars, main, record=True):
    """بيشغّل حساب الظل بعد الأساسي بنفس البيانات. بيرجّع المقارنة."""
    live_file = pa.FILE
    try:
        pa.FILE = path()
        sh = pa.load()
        if sh is None:
            sh = copy.deepcopy(main)
            sh["shadow_start"] = main["last_date"]
        # شراء الأساسي لغاه أثناء الجلسة (السهم قلب) يتلغي هنا كمان، عشان الفرق يبقى القاعدة بس
        off = {(h["name"], h["date"]) for h in main["history"] if h["side"] == "cancel"}
        sh["orders"] = [o for o in sh["orders"]
                        if not (o["side"] == "buy" and any(n == o["name"] and d > o["decided"] for n, d in off))]
        mem = copy.deepcopy(sh)
        keep, pa.load = pa.load, lambda: mem
        try:
            sh = run_account(D, dict(p, loss_cap=LOSS_CAP), bars)[0]
        finally:
            pa.load = keep
        if record:
            pa.save(sh)
    finally:
        pa.FILE = live_file
    return compare(main, sh)
